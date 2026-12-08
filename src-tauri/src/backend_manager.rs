//! backend_manager.rs
//! ─────────────────────────────────────────────────────────────────────────────
//! Manages the lifecycle of the local Quantiva desktop backend child process:
//! - Ephemeral port allocation (127.0.0.1:0)
//! - Cryptographic 32-byte hex IPC token generation
//! - Headless child process spawning (CREATE_NO_WINDOW on Windows)
//! - Health check polling (GET /api/v1/system/health with exponential backoff up to 90s)
//! - Port-bind collision retry handling
//! - Real-time startup progress / error event emission
//! - Graceful shutdown and process tree termination

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};

const STARTUP_TIMEOUT: Duration = Duration::from_secs(90);
const MAX_START_ATTEMPTS: usize = 5;
const INITIAL_POLL_INTERVAL: Duration = Duration::from_millis(250);
const MAX_POLL_INTERVAL: Duration = Duration::from_millis(1000);

const fn backend_binary_name_for_platform(is_windows: bool) -> &'static str {
    if is_windows {
        "quantiva-backend.exe"
    } else {
        "quantiva-backend"
    }
}

pub const BACKEND_BINARY_NAME: &str = backend_binary_name_for_platform(cfg!(windows));

// ── Types & Payloads ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, serde::Deserialize)]
pub struct BackendConnectionInfo {
    pub base_url: String,
    pub ipc_token: String,
    pub status: String,
}

impl serde::Serialize for BackendConnectionInfo {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(5))?;
        map.serialize_entry("baseUrl", &self.base_url)?;
        map.serialize_entry("base_url", &self.base_url)?;
        map.serialize_entry("ipcToken", &self.ipc_token)?;
        map.serialize_entry("ipc_token", &self.ipc_token)?;
        map.serialize_entry("status", &self.status)?;
        map.end()
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StartupProgressPayload {
    pub stage: String,
    pub message: String,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StartupErrorPayload {
    pub error: String,
    pub details: Option<String>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, serde::Deserialize)]
struct HealthResponse {
    status: Option<String>,
    app_version: Option<String>,
    startup_status: Option<String>,
    sqlite_status: Option<String>,
    vector_store_status: Option<String>,
}

// ── Internal State ───────────────────────────────────────────────────────────

struct InnerState {
    port: u16,
    ipc_token: String,
    base_url: String,
    status: String,
    child: Option<std::process::Child>,
}

pub struct BackendManager {
    state: Mutex<InnerState>,
}

impl Default for BackendManager {
    fn default() -> Self {
        Self::new()
    }
}

impl BackendManager {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(InnerState {
                port: 0,
                ipc_token: String::new(),
                base_url: String::new(),
                status: "stopped".to_string(),
                child: None,
            }),
        }
    }

    /// Returns the current backend connection info.
    pub fn get_connection_info(&self) -> BackendConnectionInfo {
        let state = self.state.lock().unwrap();
        BackendConnectionInfo {
            base_url: state.base_url.clone(),
            ipc_token: state.ipc_token.clone(),
            status: state.status.clone(),
        }
    }

    /// Spawns the child process and polls until healthy or timeout, retrying on port-bind collisions.
    pub async fn start(&self, app: &AppHandle) -> Result<BackendConnectionInfo, String> {
        let (binary, prefix_args) = resolve_backend_command()?;
        let overall_start = Instant::now();

        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(1500))
            .build()
            .map_err(|e| format!("Failed to build HTTP client: {}", e))?;

        let _ = app.emit(
            "backend-startup-progress",
            StartupProgressPayload {
                stage: "init".to_string(),
                message: "Starting Quantiva desktop backend...".to_string(),
                elapsed_ms: 0,
            },
        );

        let mut last_stage_emitted = String::new();

        for attempt in 1..=MAX_START_ATTEMPTS {
            if overall_start.elapsed() >= STARTUP_TIMEOUT {
                break;
            }

            // 1. Allocate ephemeral port and IPC token for this attempt.
            let port = allocate_ephemeral_port()?;
            let ipc_token = generate_ipc_token();
            let base_url = format!("http://127.0.0.1:{}", port);

            {
                let mut state = self.state.lock().unwrap();
                state.port = port;
                state.ipc_token = ipc_token.clone();
                state.base_url = base_url.clone();
                state.status = "starting".to_string();
            }

            // 2. Spawn child process without console flash on Windows.
            let parent_pid = std::process::id();
            let mut cmd = std::process::Command::new(&binary);
            for arg in &prefix_args {
                cmd.arg(arg);
            }
            cmd.arg("--port")
                .arg(port.to_string())
                .arg("--token")
                .arg(&ipc_token)
                .arg("--parent-pid")
                .arg(parent_pid.to_string());

            cmd.env("QUANTIVA_IPC_TOKEN", &ipc_token);
            cmd.env("PYTHONIOENCODING", "utf-8");
            cmd.stdout(Stdio::null());
            cmd.stderr(Stdio::piped());

            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
            }

            let sidecar_log_path = resolve_quantiva_data_dir().join("logs").join("sidecar.log");
            if let Some(parent) = sidecar_log_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(mut log_file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&sidecar_log_path)
            {
                use std::io::Write;
                let _ = writeln!(
                    log_file,
                    "[BackendManager] Spawning backend sidecar on {} (attempt {})",
                    base_url, attempt
                );
            }

            let mut child = cmd
                .spawn()
                .map_err(|e| format!("Failed to spawn backend process: {}", e))?;

            let stderr_lines = Arc::new(Mutex::new(VecDeque::<String>::with_capacity(64)));
            let stderr_log_path = sidecar_log_path.clone();
            let stderr_handle = child.stderr.take().map(|pipe| {
                let buf = Arc::clone(&stderr_lines);
                std::thread::spawn(move || {
                    use std::io::Write;
                    let mut log_file = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&stderr_log_path)
                        .ok();
                    let reader = BufReader::new(pipe);
                    for line in reader.lines().map_while(Result::ok) {
                        if let Some(ref mut file) = log_file {
                            let _ = writeln!(file, "{}", line);
                        }
                        let mut guard = buf.lock().unwrap();
                        if guard.len() >= 64 {
                            guard.pop_front();
                        }
                        guard.push_back(line);
                    }
                })
            });

            {
                let mut state = self.state.lock().unwrap();
                state.child = Some(child);
            }

            // 3. Poll health check endpoint with bounded exponential backoff.
            let health_url = format!("{}/api/v1/system/health", base_url);
            let info_url = format!("{}/api/v1/system/info", base_url);
            let mut poll_delay = INITIAL_POLL_INTERVAL;
            let mut retry_port_collision = false;

            while overall_start.elapsed() < STARTUP_TIMEOUT {
                // Check if child exited prematurely
                let exited_status = {
                    let mut state = self.state.lock().unwrap();
                    if let Some(ref mut child) = state.child {
                        match child.try_wait() {
                            Ok(Some(status)) => {
                                state.child = None;
                                Some(status)
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                };

                if let Some(exit_status) = exited_status {
                    if let Some(handle) = stderr_handle {
                        let _ = handle.join();
                    }
                    let stderr_tail = {
                        let guard = stderr_lines.lock().unwrap();
                        guard.iter().cloned().collect::<Vec<_>>().join("\n")
                    };

                    if is_port_bind_collision(&stderr_tail) && attempt < MAX_START_ATTEMPTS {
                        retry_port_collision = true;
                        let _ = app.emit(
                            "backend-startup-progress",
                            StartupProgressPayload {
                                stage: "init".to_string(),
                                message: format!(
                                    "Local port {} busy; retrying startup (attempt {}/{})...",
                                    port,
                                    attempt + 1,
                                    MAX_START_ATTEMPTS
                                ),
                                elapsed_ms: overall_start.elapsed().as_millis() as u64,
                            },
                        );
                        break;
                    }

                    let err_msg = format!(
                        "Backend process terminated prematurely with status: {}",
                        exit_status
                    );
                    {
                        let mut state = self.state.lock().unwrap();
                        state.status = "error".to_string();
                    }
                    let details = if stderr_tail.trim().is_empty() {
                        None
                    } else {
                        Some(stderr_tail)
                    };
                    let _ = app.emit(
                        "backend-startup-error",
                        StartupErrorPayload {
                            error: err_msg.clone(),
                            details,
                        },
                    );
                    return Err(err_msg);
                }

                let elapsed_ms = overall_start.elapsed().as_millis() as u64;

                let (stage, msg) = if elapsed_ms < 3000 {
                    ("database", "Initializing SQLite database & WAL journal...")
                } else if elapsed_ms < 10000 {
                    ("storage", "Loading storage & vector stores...")
                } else {
                    ("providers", "Loading AI runtime & hardware capabilities...")
                };

                if last_stage_emitted != stage {
                    last_stage_emitted = stage.to_string();
                    let _ = app.emit(
                        "backend-startup-progress",
                        StartupProgressPayload {
                            stage: stage.to_string(),
                            message: msg.to_string(),
                            elapsed_ms,
                        },
                    );
                }

                let mut ready = false;
                let mut port_hijacked = false;

                if let Ok(resp) = client.get(&health_url).send().await {
                    if resp.status().is_success() {
                        if let Ok(health) = resp.json::<HealthResponse>().await {
                            let health_ok = matches!(
                                health.status.as_deref(),
                                Some("ok") | Some("healthy")
                            );
                            let startup_ready =
                                health.startup_status.as_deref() == Some("ready");

                            if health_ok && startup_ready {
                                // Confirm this listener holds our newly minted IPC token.
                                match client
                                    .get(&info_url)
                                    .header("X-Quantiva-Token", &ipc_token)
                                    .send()
                                    .await
                                {
                                    Ok(info_resp) if info_resp.status().is_success() => {
                                        ready = true;
                                    }
                                    Ok(info_resp)
                                        if info_resp.status()
                                            == reqwest::StatusCode::UNAUTHORIZED =>
                                    {
                                        port_hijacked = true;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }

                if port_hijacked && attempt < MAX_START_ATTEMPTS {
                    self.shutdown_sync();
                    retry_port_collision = true;
                    break;
                }

                if ready {
                    let final_info = BackendConnectionInfo {
                        base_url: base_url.clone(),
                        ipc_token: ipc_token.clone(),
                        status: "ready".to_string(),
                    };

                    {
                        let mut state = self.state.lock().unwrap();
                        state.status = "ready".to_string();
                    }

                    let _ = app.emit(
                        "backend-startup-progress",
                        StartupProgressPayload {
                            stage: "ready".to_string(),
                            message: "Quantiva backend initialized successfully".to_string(),
                            elapsed_ms: overall_start.elapsed().as_millis() as u64,
                        },
                    );

                    let _ = app.emit("backend-ready", &final_info);
                    return Ok(final_info);
                }

                tokio::time::sleep(poll_delay).await;
                poll_delay = std::cmp::min(MAX_POLL_INTERVAL, poll_delay * 2);
            }

            if !retry_port_collision {
                break;
            }
        }

        // Timeout or retries exhausted — clean up any lingering child process.
        self.shutdown_sync();

        let timeout_err = format!(
            "Backend health check timed out after {} seconds",
            STARTUP_TIMEOUT.as_secs()
        );
        {
            let mut state = self.state.lock().unwrap();
            state.status = "error".to_string();
        }

        let _ = app.emit(
            "backend-startup-error",
            StartupErrorPayload {
                error: timeout_err.clone(),
                details: Some("Ensure dependencies are available and check logs.".to_string()),
            },
        );

        Err(timeout_err)
    }

    /// Restarts the child process (e.g., when changing root data directory).
    pub async fn restart(&self, app: &AppHandle) -> Result<BackendConnectionInfo, String> {
        let _ = app.emit(
            "backend-startup-progress",
            StartupProgressPayload {
                stage: "restart".to_string(),
                message: "Restarting Quantiva backend...".to_string(),
                elapsed_ms: 0,
            },
        );

        self.shutdown_sync();
        tokio::time::sleep(Duration::from_millis(500)).await;
        self.start(app).await
    }

    /// Synchronous shutdown hook for app exit.
    pub fn shutdown_sync(&self) {
        let mut state = self.state.lock().unwrap();
        state.status = "shutting_down".to_string();

        if state.port > 0 && !state.ipc_token.is_empty() {
            // Attempt clean HTTP shutdown call
            let shutdown_url = format!("127.0.0.1:{}", state.port);
            if let Ok(mut stream) = std::net::TcpStream::connect_timeout(
                &shutdown_url.parse().unwrap_or_else(|_| "127.0.0.1:80".parse().unwrap()),
                Duration::from_millis(500),
            ) {
                use std::io::Write;
                let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                let req = format!(
                    "POST /api/v1/system/shutdown HTTP/1.1\r\nHost: {}\r\nX-Quantiva-Token: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    shutdown_url, state.ipc_token
                );
                let _ = stream.write_all(req.as_bytes());
            }
        }

        if let Some(mut child) = state.child.take() {
            // Wait up to 1.5 seconds for graceful exit
            let wait_start = Instant::now();
            let mut exited = false;
            while wait_start.elapsed() < Duration::from_millis(1500) {
                if let Ok(Some(_)) = child.try_wait() {
                    exited = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }

            if !exited {
                #[cfg(target_os = "windows")]
                {
                    use std::os::windows::process::CommandExt;
                    let pid = child.id();
                    let _ = std::process::Command::new("taskkill")
                        .args(["/F", "/T", "/PID", &pid.to_string()])
                        .creation_flags(0x08000000)
                        .output();
                }

                let _ = child.kill();
                let _ = child.wait();
            }
        }

        state.port = 0;
        state.base_url.clear();
        state.ipc_token.clear();
        state.status = "stopped".to_string();
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────────

fn is_port_bind_collision(stderr_text: &str) -> bool {
    let lower = stderr_text.to_lowercase();
    lower.contains("address already in use")
        || lower.contains("10048")
        || lower.contains("eaddrinuse")
        || lower.contains("error while attempting to bind on address")
}

pub fn allocate_ephemeral_port() -> Result<u16, String> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Failed to bind TCP listener on 127.0.0.1:0: {}", e))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed to read socket address: {}", e))?
        .port();
    drop(listener);
    Ok(port)
}

pub fn generate_ipc_token() -> String {
    use rand::RngCore;
    let mut token_bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut token_bytes);
    token_bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

fn exe_dir_sidecar_candidates(exe_dir: &Path, binary_name: &str) -> Vec<PathBuf> {
    vec![
        exe_dir.join(binary_name),
        exe_dir.join("quantiva-backend").join(binary_name),
        exe_dir
            .join("resources")
            .join("quantiva-backend")
            .join(binary_name),
        exe_dir.join("bin").join(binary_name),
        exe_dir.join("resources").join(binary_name),
        exe_dir
            .join("..")
            .join("Resources")
            .join("quantiva-backend")
            .join(binary_name),
        exe_dir.join("..").join("Resources").join(binary_name),
    ]
}

fn dev_venv_python_candidates(is_windows: bool) -> Vec<PathBuf> {
    if is_windows {
        vec![
            PathBuf::from(".venv").join("Scripts").join("python.exe"),
            PathBuf::from("..")
                .join(".venv")
                .join("Scripts")
                .join("python.exe"),
            PathBuf::from("..")
                .join("..")
                .join(".venv")
                .join("Scripts")
                .join("python.exe"),
            PathBuf::from("..")
                .join("..")
                .join("..")
                .join(".venv")
                .join("Scripts")
                .join("python.exe"),
            PathBuf::from("backend")
                .join(".venv")
                .join("Scripts")
                .join("python.exe"),
            PathBuf::from("..")
                .join("backend")
                .join(".venv")
                .join("Scripts")
                .join("python.exe"),
        ]
    } else {
        vec![
            PathBuf::from(".venv").join("bin").join("python"),
            PathBuf::from("..").join(".venv").join("bin").join("python"),
            PathBuf::from("..")
                .join("..")
                .join(".venv")
                .join("bin")
                .join("python"),
            PathBuf::from("..")
                .join("..")
                .join("..")
                .join(".venv")
                .join("bin")
                .join("python"),
            PathBuf::from("backend")
                .join(".venv")
                .join("bin")
                .join("python"),
            PathBuf::from("..")
                .join("backend")
                .join(".venv")
                .join("bin")
                .join("python"),
        ]
    }
}

pub fn resolve_backend_command() -> Result<(PathBuf, Vec<String>), String> {
    // 1. Explicit override
    if let Ok(path) = std::env::var("QUANTIVA_BACKEND_PATH") {
        let p = PathBuf::from(&path);
        if p.exists() {
            return Ok((p, Vec::new()));
        }
    }

    // 2. Next to current executable (installed desktop app, macOS .app Resources, or sidecar bundle)
    if let Ok(current_exe) = std::env::current_exe() {
        if let Some(exe_dir) = current_exe.parent() {
            for candidate in exe_dir_sidecar_candidates(exe_dir, BACKEND_BINARY_NAME) {
                if candidate.exists() {
                    return Ok((candidate, Vec::new()));
                }
            }
        }
    }

    // 3. Dev candidates relative to workspace root
    let dev_candidates = [
        PathBuf::from("backend")
            .join("dist")
            .join("quantiva-backend")
            .join(BACKEND_BINARY_NAME),
        PathBuf::from("..")
            .join("backend")
            .join("dist")
            .join("quantiva-backend")
            .join(BACKEND_BINARY_NAME),
        PathBuf::from("..")
            .join("..")
            .join("backend")
            .join("dist")
            .join("quantiva-backend")
            .join(BACKEND_BINARY_NAME),
    ];
    for candidate in dev_candidates {
        if candidate.exists() {
            return Ok((candidate, Vec::new()));
        }
    }

    // 4. Fallback in dev: run project venv python (then system PATH python) + run_desktop_backend.py
    let py_scripts = [
        PathBuf::from("backend").join("run_desktop_backend.py"),
        PathBuf::from("..")
            .join("backend")
            .join("run_desktop_backend.py"),
        PathBuf::from("..")
            .join("..")
            .join("backend")
            .join("run_desktop_backend.py"),
    ];
    for script in py_scripts {
        if script.exists() {
            let python_bin = dev_venv_python_candidates(cfg!(windows))
                .into_iter()
                .find(|candidate| candidate.is_file())
                .unwrap_or_else(|| {
                    PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
                });
            return Ok((python_bin, vec![script.to_string_lossy().to_string()]));
        }
    }

    Err(format!(
        "Could not locate {} or run_desktop_backend.py",
        BACKEND_BINARY_NAME
    ))
}

fn resolve_quantiva_data_dir_from(
    quantiva_data_dir: Option<&str>,
    local_app_data: Option<&str>,
    platform_local_data_dir: Option<PathBuf>,
    is_windows: bool,
) -> PathBuf {
    if let Some(val) = quantiva_data_dir {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if is_windows {
        if let Some(val) = local_app_data {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("Quantiva");
            }
        }
    } else if let Some(dir) = platform_local_data_dir {
        if !dir.as_os_str().is_empty() {
            return dir.join("Quantiva");
        }
    }
    PathBuf::from(".").join("data")
}

pub fn resolve_quantiva_data_dir() -> PathBuf {
    let quantiva_data_dir = std::env::var("QUANTIVA_DATA_DIR").ok();
    let local_app_data = std::env::var("LOCALAPPDATA").ok();
    let platform_local_data_dir = dirs::data_local_dir();
    resolve_quantiva_data_dir_from(
        quantiva_data_dir.as_deref(),
        local_app_data.as_deref(),
        platform_local_data_dir,
        cfg!(windows),
    )
}

pub fn resolve_allowed_data_folder(
    data_dir: &Path,
    subfolder: Option<&str>,
) -> Result<PathBuf, String> {
    let target = match subfolder {
        None => data_dir.to_path_buf(),
        Some("logs") => data_dir.join("logs"),
        Some("backups") => data_dir.join("backups"),
        Some(other) => {
            return Err(format!(
                "Invalid data subfolder '{}': only 'logs' and 'backups' are permitted.",
                other
            ));
        }
    };

    if !data_dir.exists() {
        std::fs::create_dir_all(data_dir)
            .map_err(|e| format!("Failed to create Quantiva data directory: {}", e))?;
    }
    if !target.exists() {
        std::fs::create_dir_all(&target)
            .map_err(|e| format!("Failed to create target directory: {}", e))?;
    }

    let canonical_data_dir = std::fs::canonicalize(data_dir)
        .map_err(|e| format!("Failed to resolve Quantiva data directory: {}", e))?;
    let canonical_target = std::fs::canonicalize(&target)
        .map_err(|e| format!("Failed to resolve target directory: {}", e))?;

    if !canonical_target.starts_with(&canonical_data_dir) || !canonical_target.is_dir() {
        return Err(
            "Target directory escapes the Quantiva data directory or is not a directory."
                .to_string(),
        );
    }

    Ok(canonical_target)
}

#[cfg(target_os = "windows")]
fn format_explorer_path(canonical_target: &Path) -> String {
    let raw = canonical_target.to_string_lossy();
    if let Some(unc_rest) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{}", unc_rest)
    } else if let Some(stripped) = raw.strip_prefix(r"\\?\") {
        stripped.to_string()
    } else {
        raw.into_owned()
    }
}

pub fn open_data_folder(subfolder: Option<String>) -> Result<(), String> {
    let data_dir = resolve_quantiva_data_dir();
    let canonical_target = resolve_allowed_data_folder(&data_dir, subfolder.as_deref())?;

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let explorer_target = format_explorer_path(&canonical_target);
        std::process::Command::new("explorer.exe")
            .arg(&explorer_target)
            .creation_flags(0x08000000)
            .spawn()
            .map_err(|e| format!("Failed to open Windows Explorer: {}", e))?;
    }

    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(&canonical_target)
            .spawn()
            .map_err(|e| format!("Failed to open Finder: {}", e))?;
    }

    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        std::process::Command::new("xdg-open")
            .arg(&canonical_target)
            .spawn()
            .map_err(|e| format!("Failed to open file manager: {}", e))?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_data_folder_allowlist_and_traversal_blocked() {
        let unique = format!("quantiva_sec04_test_{}", std::process::id());
        let temp_root = std::env::temp_dir().join(unique);
        let _ = std::fs::remove_dir_all(&temp_root);

        let root_ok = resolve_allowed_data_folder(&temp_root, None).expect("None should resolve root");
        assert!(root_ok.is_dir());

        let logs_ok = resolve_allowed_data_folder(&temp_root, Some("logs"))
            .expect("logs subfolder should be allowed");
        assert!(logs_ok.starts_with(&root_ok));
        assert!(logs_ok.ends_with("logs"));
        assert!(logs_ok.is_dir());

        let backups_ok = resolve_allowed_data_folder(&temp_root, Some("backups"))
            .expect("backups subfolder should be allowed");
        assert!(backups_ok.starts_with(&root_ok));
        assert!(backups_ok.ends_with("backups"));
        assert!(backups_ok.is_dir());

        for bad in [
            "",
            "../",
            "..\\Windows",
            "../../System32",
            "C:\\Windows",
            "logs/../../etc",
            "database",
            "security",
        ] {
            assert!(
                resolve_allowed_data_folder(&temp_root, Some(bad)).is_err(),
                "expected error for disallowed subfolder '{}'",
                bad
            );
        }

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn port_bind_collision_detection() {
        assert!(is_port_bind_collision(
            "ERROR: [Errno 10048] error while attempting to bind on address ('127.0.0.1', 50000)"
        ));
        assert!(is_port_bind_collision("OSError: [Errno 98] Address already in use"));
        assert!(!is_port_bind_collision("ImportError: No module named foo"));
    }

    #[test]
    fn sidecar_binary_name_and_bundle_candidates() {
        assert_eq!(backend_binary_name_for_platform(true), "quantiva-backend.exe");
        assert_eq!(backend_binary_name_for_platform(false), "quantiva-backend");
        assert_eq!(
            BACKEND_BINARY_NAME,
            backend_binary_name_for_platform(cfg!(windows))
        );

        let macos_exe_dir = PathBuf::from("/Applications/Quantiva.app/Contents/MacOS");
        let candidates = exe_dir_sidecar_candidates(&macos_exe_dir, "quantiva-backend");
        assert!(candidates.contains(
            &macos_exe_dir
                .join("..")
                .join("Resources")
                .join("quantiva-backend")
                .join("quantiva-backend")
        ));
        assert!(candidates.contains(
            &macos_exe_dir
                .join("..")
                .join("Resources")
                .join("quantiva-backend")
        ));

        let unix_venvs = dev_venv_python_candidates(false);
        assert_eq!(unix_venvs.len(), dev_venv_python_candidates(true).len());
        assert!(unix_venvs.contains(
            &PathBuf::from("..")
                .join("..")
                .join("..")
                .join(".venv")
                .join("bin")
                .join("python")
        ));
        assert!(unix_venvs.contains(
            &PathBuf::from("..")
                .join("backend")
                .join(".venv")
                .join("bin")
                .join("python")
        ));
    }

    #[test]
    fn quantiva_data_dir_resolution_and_fallbacks() {
        // Explicit QUANTIVA_DATA_DIR override takes precedence on all platforms.
        assert_eq!(
            resolve_quantiva_data_dir_from(
                Some("  /custom/quantiva-data  "),
                Some("C:\\Users\\Alice\\AppData\\Local"),
                Some(PathBuf::from("/home/alice/.local/share")),
                true,
            ),
            PathBuf::from("/custom/quantiva-data")
        );
        assert_eq!(
            resolve_quantiva_data_dir_from(
                Some("/custom/unix-data"),
                None,
                Some(PathBuf::from("/home/alice/.local/share")),
                false,
            ),
            PathBuf::from("/custom/unix-data")
        );

        // Windows uses LOCALAPPDATA/Quantiva when QUANTIVA_DATA_DIR is unset or blank.
        assert_eq!(
            resolve_quantiva_data_dir_from(
                Some("   "),
                Some("C:\\Users\\Alice\\AppData\\Local"),
                Some(PathBuf::from("C:\\Fallback")),
                true,
            ),
            PathBuf::from("C:\\Users\\Alice\\AppData\\Local").join("Quantiva")
        );

        // macOS/Linux uses dirs::data_local_dir()/Quantiva when QUANTIVA_DATA_DIR is unset.
        assert_eq!(
            resolve_quantiva_data_dir_from(
                None,
                Some("ignored-on-unix"),
                Some(PathBuf::from("/Users/alice/Library/Application Support")),
                false,
            ),
            PathBuf::from("/Users/alice/Library/Application Support").join("Quantiva")
        );
        assert_eq!(
            resolve_quantiva_data_dir_from(
                None,
                None,
                Some(PathBuf::from("/home/alice/.local/share")),
                false,
            ),
            PathBuf::from("/home/alice/.local/share").join("Quantiva")
        );

        // Falls back to ./data when no env var or platform directory is available.
        assert_eq!(
            resolve_quantiva_data_dir_from(None, None, None, true),
            PathBuf::from(".").join("data")
        );
        assert_eq!(
            resolve_quantiva_data_dir_from(None, Some("   "), None, true),
            PathBuf::from(".").join("data")
        );
        assert_eq!(
            resolve_quantiva_data_dir_from(None, None, None, false),
            PathBuf::from(".").join("data")
        );
    }
}
