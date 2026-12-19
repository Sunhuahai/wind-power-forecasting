#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! Windows Tauri 2 shell: reuse the existing WindDesk 1.5 web UI and Python sidecar.
//! The compatibility EXE is built from the existing host launcher; this binary is
//! only produced on Windows with WebView2 + Rust after `cargo tauri build`.
mod sidecar;

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{Manager, RunEvent, Url, WebviewUrl, WebviewWindowBuilder};

struct Sidecar(Mutex<Option<Child>>);

fn sidecar_root() -> PathBuf {
    if let Ok(root) = std::env::var("WINDDESK_SIDECAR_ROOT") {
        return PathBuf::from(root);
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn packaged_sidecar(root: &std::path::Path) -> Option<PathBuf> {
    for candidate in [
        root.join("WindDesk-Champion.exe"),
        root.join("winddesk-sidecar.exe"),
        root.join("sidecar").join("WindDesk-Champion.exe"),
        root.join("sidecar").join("winddesk-sidecar.exe"),
    ] {
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn startup_timeout() -> Duration {
    let parsed = std::env::var("WINDDESK_STARTUP_TIMEOUT_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(sidecar::DEFAULT_STARTUP_TIMEOUT);
    parsed.clamp(sidecar::MIN_STARTUP_TIMEOUT, sidecar::MAX_STARTUP_TIMEOUT)
}

fn start_sidecar() -> Result<(Url, Child), Box<dyn std::error::Error>> {
    let root = sidecar_root();
    let profile = std::env::var("WINDDESK_PROFILE").unwrap_or_else(|_| "history".into());
    let mut side_args = vec!["--no-browser", "--port", "0"];
    if profile != "workspace" {
        side_args.insert(0, "--demo");
    }
    let mut command;
    let configured = std::env::var("WINDDESK_SIDECAR_EXE")
        .ok()
        .map(PathBuf::from);
    let discovered = configured.or_else(|| packaged_sidecar(&root));
    if let Some(exe) = discovered {
        // Preferred packaged path: WindDesk-Champion.exe embeds the full CPython
        // runtime and server; no python.exe path is required for ordinary users.
        if !exe.is_file() {
            return Err(format!("未找到 sidecar 可执行文件：{}", exe.display()).into());
        }
        command = Command::new(exe);
        command.args(&side_args);
    } else {
        let python = std::env::var("WINDDESK_PYTHON").unwrap_or_else(|_| {
            let bundled = root.join("python").join("python.exe");
            if bundled.is_file() {
                bundled.to_string_lossy().into_owned()
            } else {
                "python".into()
            }
        });
        let server = root.join("server.py");
        if !server.is_file() {
            return Err(format!("未找到 WindDesk 服务文件：{}；请设置 WINDDESK_SIDECAR_EXE 指向兼容版启动器，或提供 server.py 与 WINDDESK_PYTHON", server.display()).into());
        }
        command = Command::new(python);
        command.arg(&server).args(&side_args);
    }
    let mut child = command
        .current_dir(&root)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;
    let Some(stdout) = child.stdout.take() else {
        sidecar::stop_child(&mut child);
        return Err("无法读取本地服务输出".into());
    };
    let line = match sidecar::read_first_line(stdout, startup_timeout()) {
        Ok(line) => line,
        Err(error) => {
            sidecar::stop_child(&mut child);
            return Err(error.into());
        }
    };
    let url = match sidecar::parse_startup_url(&line) {
        Ok(url) => url,
        Err(error) => {
            sidecar::stop_child(&mut child);
            return Err(error.into());
        }
    };
    match Url::parse(url) {
        Ok(parsed) => Ok((parsed, child)),
        Err(error) => {
            sidecar::stop_child(&mut child);
            Err(format!("本地服务回环地址无效：{error}").into())
        }
    }
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let (mut url, mut child) = start_sidecar().map_err(|e| e.to_string())?;
            let atlas_style = std::env::var("WINDDESK_UI").ok().as_deref() == Some("atlas")
                || sidecar_root().join("ui_mode_atlas").is_file();
            let window_title = if atlas_style {
                url.set_path("/atlas.html");
                "WindDesk 增强版 · 风迹网页风格"
            } else {
                "WindDesk 增强版 · 原版风格"
            };
            if let Err(error) = WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                .title(window_title)
                .inner_size(1366.0, 768.0)
                .min_inner_size(1180.0, 700.0)
                .build()
            {
                sidecar::stop_child(&mut child);
                return Err(error.into());
            }
            app.manage(Sidecar(Mutex::new(Some(child))));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("WindDesk Tauri 启动失败")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                if let Some(sidecar) = app.try_state::<Sidecar>() {
                    if let Ok(mut guard) = sidecar.0.lock() {
                        if let Some(child) = guard.as_mut() {
                            let _ = child.kill();
                            let _ = child.wait();
                        }
                    }
                }
            }
        });
}
