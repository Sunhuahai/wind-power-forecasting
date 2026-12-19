//! Bounded startup handshake and child cleanup for the Windows Tauri shell.
use std::io::{BufRead, BufReader, Read};
use std::process::Child;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

pub const DEFAULT_STARTUP_TIMEOUT: Duration = Duration::from_secs(15);
pub const MIN_STARTUP_TIMEOUT: Duration = Duration::from_millis(500);
pub const MAX_STARTUP_TIMEOUT: Duration = Duration::from_secs(120);

/// Read the sidecar's first stdout line within `timeout` milliseconds.
pub fn read_first_line<R: Read + Send + 'static>(reader: R, timeout: Duration) -> Result<String, String> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let mut reader = BufReader::new(reader);
        let mut line = String::new();
        let result = reader
            .read_line(&mut line)
            .map(|_| line)
            .map_err(|error| format!("读取本地服务输出失败：{error}"));
        let _ = sender.send(result);
    });
    match receiver.recv_timeout(timeout) {
        Ok(result) => result,
        Err(mpsc::RecvTimeoutError::Timeout) => Err(format!(
            "本地服务在 {:.1} 秒内未返回回环地址",
            timeout.as_secs_f64()
        )),
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            Err("本地服务输出读取线程异常结束".to_string())
        }
    }
}

pub fn parse_startup_url(line: &str) -> Result<&str, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Err("本地服务未返回回环地址就退出了".to_string());
    }
    trimmed
        .split_whitespace()
        .find(|part| part.starts_with("http://127.0.0.1:"))
        .ok_or_else(|| {
            let preview: String = trimmed.chars().take(160).collect();
            format!("本地服务未返回回环地址：{preview}")
        })
}

pub fn stop_child(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};
    use std::time::Instant;

    #[test]
    fn bounded_wait_times_out_and_cleanup_terminates_child() {
        let mut child = Command::new("sh")
            .args(["-c", "sleep 5"])
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn sleep");
        let stdout = child.stdout.take().expect("stdout");
        let started = Instant::now();
        let error = read_first_line(stdout, Duration::from_millis(120)).unwrap_err();
        assert!(error.contains("未返回回环地址"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(2));
        stop_child(&mut child);
        assert!(child.try_wait().expect("try_wait").is_some());
    }

    #[test]
    fn reads_loopback_url_and_rejects_empty_or_unrelated_lines() {
        let mut child = Command::new("sh")
            .args(["-c", "printf 'WindDesk V1.5 http://127.0.0.1:4321/   Ctrl+C\\n'"])
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn printf");
        let line = read_first_line(child.stdout.take().expect("stdout"), Duration::from_secs(2))
            .expect("line");
        assert_eq!(parse_startup_url(&line).unwrap(), "http://127.0.0.1:4321/");
        let _ = child.wait();
        assert!(parse_startup_url("").is_err());
        assert!(parse_startup_url("only a log line").is_err());
    }
}
