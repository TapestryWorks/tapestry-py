use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

use async_trait::async_trait;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_async_runtimes::tokio::{future_into_py, get_runtime};
use serde_json::Value;
use tapestry_core::{
    EventStore, GenaiModelClient, GenaiProviderConfig, InMemoryEventStore, MockModelClient,
    ModelClient, TapestryThread, ThreadHandle, Tool, ToolRegistry,
};
use tapestry_protocol::{Command, Event, EventMsg, ThreadSettings, ToolCall, ToolResult, ToolSpec};
use tokio::sync::{mpsc, watch, Mutex, OnceCell, OwnedMutexGuard};
use tokio::task::AbortHandle;

pyo3::create_exception!(tapestry, TapestryError, PyRuntimeError);

fn runtime_error(error: impl std::fmt::Display) -> PyErr {
    TapestryError::new_err(error.to_string())
}

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

struct PythonTool {
    spec: ToolSpec,
    callback: Arc<Py<PyAny>>,
}

#[async_trait]
impl Tool for PythonTool {
    fn name(&self) -> &str {
        &self.spec.name
    }

    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    fn requires_call_description(&self) -> bool {
        false
    }

    async fn execute(&self, call: &ToolCall) -> ToolResult {
        let callback = self.callback.clone();
        let arguments = call.arguments.to_string();
        let output = tokio::task::spawn_blocking(move || {
            Python::attach(|py| {
                callback
                    .call1(py, (arguments,))
                    .and_then(|value| value.extract::<String>(py))
                    .map_err(|error| error.to_string())
            })
        })
        .await;

        match output {
            Ok(Ok(output)) => ToolResult::completed(call, output),
            Ok(Err(error)) => ToolResult::failed(call, error),
            Err(error) => ToolResult::failed(call, error.to_string()),
        }
    }
}

type EventResult = Result<Event, String>;

#[pyclass]
struct NativeTurn {
    events: Arc<Mutex<mpsc::Receiver<EventResult>>>,
}

#[pymethods]
impl NativeTurn {
    fn next<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let events = self.events.clone();
        future_into_py(py, async move {
            match events.lock().await.recv().await {
                Some(Ok(event)) => serde_json::to_string(&event)
                    .map(Some)
                    .map_err(runtime_error),
                Some(Err(error)) => Err(runtime_error(error)),
                None => Ok(None),
            }
        })
    }
}

struct Session {
    handle: ThreadHandle,
    store: Arc<InMemoryEventStore>,
    settings: ThreadSettings,
    configured: OnceCell<()>,
    active_turn: Arc<Mutex<()>>,
    last_position: AtomicU64,
    worker_stopped: watch::Receiver<()>,
}

impl Session {
    async fn forward_turn(
        &self,
        command: Command,
        permit: OwnedMutexGuard<()>,
        output: &mpsc::Sender<EventResult>,
    ) -> Result<(), String> {
        if output.is_closed() {
            return Ok(());
        }

        let mut stopped = self.worker_stopped.clone();
        self.configured
            .get_or_try_init(|| async {
                self.handle
                    .submit(Command::UpdateSettings {
                        settings: self.settings.clone(),
                    })
                    .await
                    .map(|_| ())
            })
            .await
            .map_err(|error| error.to_string())?;

        let mut events = self
            .handle
            .subscribe(self.last_position.load(Ordering::Relaxed))
            .await
            .map_err(|error| error.to_string())?;
        let submission = self
            .handle
            .submit(command)
            .await
            .map_err(|error| error.to_string())?;

        loop {
            let next = tokio::select! {
                biased;
                next = events.next() => next,
                _ = stopped.changed() => return Err("agent session closed before the turn completed".into()),
            };
            let event = next
                .ok_or("agent event stream closed before the turn completed")?
                .map_err(|error| error.to_string())?;
            if event.id != submission {
                continue;
            }
            let terminal = matches!(
                &event.msg,
                EventMsg::TurnComplete(_) | EventMsg::TurnAborted(_) | EventMsg::Error(_)
            );
            if terminal {
                self.last_position
                    .store(event.log_position, Ordering::Relaxed);
                drop(permit);
                let _ = output.send(Ok(event)).await;
                return Ok(());
            }

            tokio::select! {
                _ = output.send(Ok(event)) => {},
                _ = stopped.changed() => return Err("agent session closed before the turn completed".into()),
            }
        }
    }
}

#[pyclass]
struct NativeSession {
    session: Option<Arc<Session>>,
    worker: AbortHandle,
}

#[pymethods]
impl NativeSession {
    #[new]
    #[pyo3(signature = (model, settings_json, tools, *, api_key=None, api_key_env=None, endpoint=None))]
    fn new(
        py: Python<'_>,
        model: String,
        settings_json: &str,
        tools: Vec<(String, String, String, Py<PyAny>)>,
        api_key: Option<String>,
        api_key_env: Option<String>,
        endpoint: Option<String>,
    ) -> PyResult<Self> {
        let mut settings: ThreadSettings =
            serde_json::from_str(settings_json).map_err(value_error)?;
        if settings
            .memory_compression
            .is_some_and(|policy| !policy.is_valid())
        {
            return Err(value_error(
                "memory compression requires 0 < target_bytes < trigger_bytes",
            ));
        }
        settings.model = Some(model.clone());

        let mut registry = ToolRegistry::new();
        for (name, description, schema, callback) in tools {
            if registry.get(&name).is_some() {
                return Err(value_error(format!("duplicate tool name: {name}")));
            }
            if !callback.bind(py).is_callable() {
                return Err(PyTypeError::new_err(format!(
                    "tool {name} must be callable"
                )));
            }
            let parameters: Value = serde_json::from_str(&schema).map_err(value_error)?;
            registry.register(Arc::new(PythonTool {
                spec: ToolSpec {
                    name,
                    description,
                    parameters,
                },
                callback: Arc::new(callback),
            }));
        }

        let store = Arc::new(InMemoryEventStore::new());
        let runtime = get_runtime();
        let _enter = runtime.enter();
        let model_client: Arc<dyn ModelClient> = if model == "mock-model" {
            Arc::new(MockModelClient)
        } else {
            let mut config = GenaiProviderConfig::new(model);
            config.api_key = api_key;
            config.api_key_env = api_key_env;
            config.endpoint = endpoint;
            Arc::new(GenaiModelClient::from_config(&config).map_err(runtime_error)?)
        };
        let (worker, handle) = TapestryThread::builder(model_client, Arc::new(registry))
            .event_store(store.clone())
            .spawn();
        let abort = worker.abort_handle();
        let (stopped_tx, worker_stopped) = watch::channel(());
        runtime.spawn(async move {
            let _ = worker.join().await;
            drop(stopped_tx);
        });

        Ok(Self {
            session: Some(Arc::new(Session {
                handle,
                store,
                settings,
                configured: OnceCell::new(),
                active_turn: Arc::new(Mutex::new(())),
                last_position: AtomicU64::new(0),
                worker_stopped,
            })),
            worker: abort,
        })
    }

    #[getter]
    fn thread_id(&self) -> PyResult<String> {
        Ok(self.session()?.handle.thread_id().to_string())
    }

    fn start_turn(&self, content: String, name: Option<String>) -> PyResult<NativeTurn> {
        let session = self.session()?.clone();
        let permit = session
            .active_turn
            .clone()
            .try_lock_owned()
            .map_err(|_| runtime_error("a turn is already running in this agent session"))?;
        let (output, events) = mpsc::channel(64);
        let command = Command::StartTurn {
            content,
            name,
            turn_id: None,
        };
        get_runtime().spawn(async move {
            if let Err(error) = session.forward_turn(command, permit, &output).await {
                let _ = output.send(Err(error)).await;
            }
        });
        Ok(NativeTurn {
            events: Arc::new(Mutex::new(events)),
        })
    }

    fn history<'py>(&self, py: Python<'py>, after: u64) -> PyResult<Bound<'py, PyAny>> {
        let session = self.session()?.clone();
        future_into_py(py, async move {
            let events = session
                .store
                .read_after(session.handle.thread_id(), after)
                .await
                .map_err(runtime_error)?;
            serde_json::to_string(&events).map_err(runtime_error)
        })
    }

    fn close(&mut self) {
        self.worker.abort();
        self.session = None;
    }
}

impl NativeSession {
    fn session(&self) -> PyResult<&Arc<Session>> {
        self.session
            .as_ref()
            .ok_or_else(|| runtime_error("agent session is closed"))
    }
}

impl Drop for NativeSession {
    fn drop(&mut self) {
        self.worker.abort();
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeSession>()?;
    module.add_class::<NativeTurn>()?;
    module.add("TapestryError", module.py().get_type::<TapestryError>())?;
    Ok(())
}
