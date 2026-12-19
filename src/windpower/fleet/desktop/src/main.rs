mod model;

use chrono::{DateTime, Duration, NaiveDate, NaiveDateTime};
use model::{Models, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    env, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, Mutex},
    thread,
    time::{Duration as StdDuration, Instant, SystemTime, UNIX_EPOCH},
};
use tiny_http::{Header, Method, Request, Response, Server};

const NORMAL: i64 = 6 * 3600;
const RETRY: i64 = 900;
const MAX_BODY: usize = 1024 * 1024;
const MAX_SCADA_AGE: i64 = 1800;
const SCADA_CHECK_SECS: u64 = 1;
const LOOP_TIMEOUT_MS: u64 = 1000;
const DOWNLOAD_URL: &str = "https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=wind_speed_100m,wind_direction_100m&wind_speed_unit=ms&timezone=Asia%2FShanghai&forecast_days=8&models=gfs_global";

fn now() -> NaiveDateTime {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    DateTime::from_timestamp(secs + 28800, 0)
        .map(|d| d.naive_utc())
        .unwrap_or_default()
}

fn directory() -> Result<PathBuf> {
    if let Some(path) = env::var_os("WIND_ATLAS_HOME") {
        return Ok(PathBuf::from(path));
    }
    let base = env::var_os("LOCALAPPDATA")
        .or_else(|| env::var_os("HOME"))
        .ok_or_else(|| "缺少用户目录".to_string())?;
    Ok(PathBuf::from(base).join("WindAtlas"))
}

fn resolve_model_path(exe: &Path) -> Result<PathBuf> {
    if let Some(path) = env::var_os("WIND_ATLAS_MODELS") {
        return Ok(PathBuf::from(path));
    }
    let beside = exe
        .parent()
        .ok_or_else(|| "无法定位程序目录".to_string())?
        .join("models.json");
    #[cfg(target_os = "macos")]
    {
        let resource = exe
            .parent()
            .and_then(Path::parent)
            .map(|p| p.join("Resources/models.json"));
        if !beside.exists() {
            if let Some(path) = resource.filter(|p| p.exists()) {
                return Ok(path);
            }
        }
    }
    Ok(beside)
}

fn save(path: &Path, value: &Value) -> Result<()> {
    let tmp = path.with_extension(format!("{}.part", std::process::id()));
    fs::write(&tmp, value.to_string())
        .and_then(|_| fs::rename(&tmp, path))
        .map_err(|_| {
            let _ = fs::remove_file(&tmp);
            "无法保存本地快照".to_string()
        })
}

fn download(models: &Models) -> Result<Value> {
    let [lat, lon] = models.grid()?;
    let url = DOWNLOAD_URL
        .replace("{lat}", &lat.to_string())
        .replace("{lon}", &lon.to_string());
    #[cfg(windows)]
    let curl =
        PathBuf::from(env::var_os("SystemRoot").ok_or("缺少系统目录")?).join("System32/curl.exe");
    #[cfg(not(windows))]
    let curl = PathBuf::from("curl");
    let response = Command::new(curl)
        .args([
            "-q",
            "-fsS",
            "--connect-timeout",
            "8",
            "--max-time",
            "20",
            "--retry",
            "1",
            "--retry-delay",
            "1",
            "--compressed",
            "--max-filesize",
            "262144",
            &url,
        ])
        .output()
        .map_err(|_| "找不到系统 curl".to_string())?;
    if !response.status.success() {
        return Err("气象下载失败，请检查网络或数据源配额".into());
    }
    if response.stdout.len() > 262144 {
        return Err("气象响应超过大小限制".into());
    }
    let raw = String::from_utf8(response.stdout).map_err(|_| "响应编码错误".to_string())?;
    let received = now();
    let mut forecast = models.week(&raw, received)?;
    forecast["source"] = json!("Open-Meteo · GFS Global");
    forecast["notice"] = json!("8天滚动研究试算；无18Z批次证明；仅非商用");
    Ok(forecast)
}

fn parse_stamp(text: &str) -> Option<NaiveDateTime> {
    NaiveDateTime::parse_from_str(text, "%Y-%m-%d %H:%M:%S")
        .or_else(|_| NaiveDateTime::parse_from_str(text, "%Y-%m-%d %H:%M"))
        .ok()
}

fn age_at(stamp: &str, at: NaiveDateTime) -> i64 {
    parse_stamp(stamp)
        .map(|v| (at - v).num_seconds())
        .unwrap_or(i64::MAX)
}

fn valid_feed(feed: &Value) -> bool {
    let Some(received) = feed
        .get("received")
        .and_then(Value::as_str)
        .and_then(parse_stamp)
    else {
        return false;
    };
    let Some(days) = feed.get("days").and_then(Value::as_array) else {
        return false;
    };
    if days.len() != 7 {
        return false;
    }
    days.iter().enumerate().all(|(i, day)| {
        let date = day
            .get("date")
            .and_then(Value::as_str)
            .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok());
        let series = ["tree", "spline", "speed"].iter().all(|key| {
            day.get(*key).and_then(Value::as_array).is_some_and(|a| {
                a.len() == 24 && a.iter().all(|v| v.as_f64().is_some_and(f64::is_finite))
            })
        });
        date == Some(received.date() + Duration::days(i as i64 + 1)) && series
    })
}

fn load_feed(path: &Path) -> Value {
    fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .filter(valid_feed)
        .unwrap_or(Value::Null)
}

fn due_at(feed: &Value, at: NaiveDateTime) -> bool {
    if !valid_feed(feed) {
        return true;
    }
    let stamp = feed["received"].as_str().unwrap_or("");
    let age = age_at(stamp, at);
    !(0..NORMAL).contains(&age) || parse_stamp(stamp).is_none_or(|v| v.date() != at.date())
}

fn expired_at(feed: &Value, at: NaiveDateTime) -> bool {
    !feed.is_null() && due_at(feed, at)
}

#[derive(Serialize)]
struct StateBody<'a> {
    week: &'a Value,
    enabled: bool,
    busy: bool,
    error: &'a str,
    expired: bool,
    now: String,
    ultra: Option<&'a Value>,
    reason: Option<&'a str>,
    revision: u64,
}

fn state_json(
    feed: &Value,
    enabled: bool,
    busy: bool,
    error: &str,
    at: NaiveDateTime,
    obs: &Result<Value>,
    revision: u64,
) -> String {
    let body = StateBody {
        week: feed,
        enabled,
        busy,
        error,
        expired: expired_at(feed, at),
        now: at.to_string(),
        ultra: obs.as_ref().ok(),
        reason: obs.as_ref().err().map(String::as_str),
        revision,
    };
    serde_json::to_string(&body).unwrap_or_else(|_| "{}".to_string())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScadaStamp {
    len: u64,
    modified: Option<SystemTime>,
}

fn scada_stamp(dir: &Path) -> Option<ScadaStamp> {
    let meta = fs::metadata(dir.join("scada.csv")).ok()?;
    Some(ScadaStamp {
        len: meta.len(),
        modified: meta.modified().ok(),
    })
}

enum Reply {
    Json(Value),
    Raw(String),
}

fn scada(models: &Models, dir: &Path, at: NaiveDateTime) -> Result<Value> {
    let path = dir.join("scada.csv");
    let size = fs::metadata(&path)
        .map_err(|_| "等待本地 scada.csv".to_string())?
        .len();
    if size > MAX_BODY as u64 {
        return Err("实测文件超过 1 MB".into());
    }
    if size == 0 {
        return Err("等待本地 scada.csv".into());
    }
    let text = fs::read_to_string(&path).map_err(|_| "无法读取实测".to_string())?;
    let result = models.rolling(&text, at)?;
    if age_at(result["issue"].as_str().unwrap_or(""), at) > MAX_SCADA_AGE {
        return Err("实测已超过 30 分钟，暂停实时滚动".into());
    }
    Ok(result)
}

fn launch(url: &str) {
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg(url).spawn();
    #[cfg(target_os = "linux")]
    let _ = Command::new("xdg-open").arg(url).spawn();
    #[cfg(windows)]
    let _ = Command::new("rundll32.exe")
        .args(["url.dll,FileProtocolHandler", url])
        .spawn();
}

fn header(req: &Request, name: &'static str) -> Option<String> {
    req.headers()
        .iter()
        .find(|h| h.field.equiv(name))
        .map(|h| h.value.as_str().to_string())
}

fn authorized(
    method: &Method,
    host: Option<&str>,
    origin: Option<&str>,
    content_type: Option<&str>,
    expected_host: &str,
    expected_origin: &str,
) -> bool {
    host == Some(expected_host)
        && (*method == Method::Get
            || (origin == Some(expected_origin)
                && content_type.is_some_and(|v| v.trim().eq_ignore_ascii_case("text/plain"))))
}

fn usage() -> &'static str {
    "风迹 Wind Atlas 本地客户端\n\
     直接运行启动本地控制台并打开浏览器；数据保存在 WIND_ATLAS_HOME 或用户目录 WindAtlas。\n\
     选项：\n\
       --once                 仅下载并保存一次 8 天气象快照后退出\n\
       --no-browser           不自动打开浏览器\n\
       --week <forecast.json> [--bench] [--at \"YYYY-MM-DD HH:MM:SS\"]\n\
       --ultra <scada.csv> [--bench] [--at \"YYYY-MM-DD HH:MM:SS\"]\n\
       --help"
}

fn cli_value(args: &[String], flag: &str) -> Result<Option<String>> {
    match args.iter().position(|a| a == flag) {
        None => Ok(None),
        Some(i) => args
            .get(i + 1)
            .cloned()
            .map(Some)
            .ok_or_else(|| format!("{flag} 缺少参数")),
    }
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{}", usage());
        return Ok(());
    }
    let exe = env::current_exe()?;
    let model_path =
        resolve_model_path(&exe).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    let models: Models = serde_json::from_slice(
        &fs::read(&model_path)
            .map_err(|e| format!("无法读取模型文件 {}: {e}", model_path.display()))?,
    )
    .map_err(|e| format!("模型文件无效 {}: {e}", model_path.display()))?;

    if matches!(args.first().map(String::as_str), Some("--week" | "--ultra")) {
        let mode = args[0].as_str();
        let path = args.get(1).ok_or_else(|| format!("{mode} 需要文件路径"))?;
        let at = match cli_value(&args, "--at")? {
            Some(text) => parse_stamp(&text).ok_or("--at 时间格式应为 YYYY-MM-DD HH:MM:SS")?,
            None => now(),
        };
        let raw = fs::read_to_string(path)?;
        let calc = || match mode {
            "--ultra" => models.rolling(&raw, at),
            _ => models.week(&raw, at),
        };
        if args.iter().any(|s| s == "--bench") {
            let start = Instant::now();
            let n = 500;
            for _ in 0..n {
                std::hint::black_box(calc()?);
            }
            eprintln!(
                "mean_us={:.2}",
                start.elapsed().as_secs_f64() * 1e6 / n as f64
            );
        }
        println!("{}", calc()?);
        return Ok(());
    }
    if !args.is_empty()
        && !args
            .iter()
            .all(|a| matches!(a.as_str(), "--once" | "--no-browser"))
    {
        return Err("不支持的参数，请使用 --help".into());
    }

    let dir = directory().map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    fs::create_dir_all(&dir)?;
    let cache = dir.join("forecast.json");
    if args.iter().any(|s| s == "--once") {
        let feed = download(&models).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        save(&cache, &feed).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        println!("{}", feed);
        return Ok(());
    }

    let server = Server::http("127.0.0.1:0").map_err(|e| e.to_string())?;
    let addr = server.server_addr().to_string();
    let origin = format!("http://{addr}");
    println!("{origin}/");
    let _ = std::io::stdout().flush();
    if !args.iter().any(|a| a == "--no-browser") {
        launch(&origin);
    }
    let mut feed = load_feed(&cache);
    let mut enabled = !dir.join("paused").exists();
    let mut error = String::new();
    let mut force = false;
    let mut next = Instant::now();
    let mut next_obs = Instant::now();
    let mut obs: Result<Value> = Err("等待实测".to_string());
    let mut scada_seen: Option<Option<ScadaStamp>> = None;
    let mut revision = 1u64;
    let mut cached_state: Option<(u64, String, String)> = None;
    let models = Arc::new(models);
    let pending: Arc<Mutex<Option<Result<Value>>>> = Arc::new(Mutex::new(None));
    let mut busy = false;
    let mut quit = false;
    loop {
        if let Some(result) = pending.lock().unwrap().take() {
            busy = false;
            revision += 1;
            match result {
                Ok(v) => {
                    feed = v;
                    error = save(&cache, &feed).err().unwrap_or_default();
                    next = Instant::now() + StdDuration::from_secs(30);
                    revision += 1;
                }
                Err(e) => {
                    error = e;
                    next = Instant::now() + StdDuration::from_secs(RETRY as u64);
                }
            }
        }
        if !busy && (force || (enabled && due_at(&feed, now()) && Instant::now() >= next)) {
            busy = true;
            force = false;
            error.clear();
            revision += 1;
            let slot = pending.clone();
            let m = models.clone();
            thread::spawn(move || {
                let result = download(&m);
                *slot.lock().unwrap() = Some(result);
            });
        }
        if Instant::now() >= next_obs {
            let at = now();
            let stamp = scada_stamp(&dir);
            if scada_seen != Some(stamp) {
                scada_seen = Some(stamp);
                obs = scada(&models, &dir, at);
                revision += 1;
            } else if obs.as_ref().is_ok_and(|value| {
                age_at(value["issue"].as_str().unwrap_or(""), at) > MAX_SCADA_AGE
            }) {
                obs = Err("实测已超过 30 分钟，暂停实时滚动".into());
                revision += 1;
            }
            next_obs = Instant::now() + StdDuration::from_secs(SCADA_CHECK_SECS);
        }
        let Some(mut req) = server.recv_timeout(StdDuration::from_millis(LOOP_TIMEOUT_MS))? else {
            continue;
        };
        let method = req.method().clone();
        let url = req.url().to_string();
        let host = header(&req, "Host");
        let req_origin = header(&req, "Origin");
        let content_type = header(&req, "Content-Type");
        let allowed = authorized(
            &method,
            host.as_deref(),
            req_origin.as_deref(),
            content_type.as_deref(),
            &addr,
            &origin,
        );
        if allowed && method == Method::Get && url == "/favicon.ico" {
            let mut reply = Response::empty(204);
            reply.add_header(Header::from_bytes("Cache-Control", "no-store").unwrap());
            let _ = req.respond(reply);
            continue;
        }
        let html = allowed && method == Method::Get && url == "/";
        let response: Result<Reply> = if !allowed {
            Err("来源不匹配".into())
        } else {
            match (&method, url.as_str()) {
                (&Method::Get, "/") => Ok(Reply::Json(Value::Null)),
                (&Method::Get, "/state") => {
                    let at = now();
                    let stamp = at.to_string();
                    let body = match &cached_state {
                        Some((rev, when, body)) if *rev == revision && *when == stamp => {
                            body.clone()
                        }
                        _ => {
                            let body = state_json(&feed, enabled, busy, &error, at, &obs, revision);
                            cached_state = Some((revision, stamp, body.clone()));
                            body
                        }
                    };
                    Ok(Reply::Raw(body))
                }
                (&Method::Post, "/sync") => {
                    if !busy {
                        force = true;
                        next = Instant::now();
                        if !error.is_empty() {
                            error.clear();
                            revision += 1;
                        }
                    }
                    Ok(Reply::Json(json!(true)))
                }
                (&Method::Post, "/toggle") => {
                    let path = dir.join("paused");
                    let result = if enabled {
                        fs::write(&path, "paused").map_err(|_| "无法保存采集设置".to_string())
                    } else {
                        match fs::remove_file(&path) {
                            Ok(()) => Ok(()),
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                            Err(_) => Err("无法保存采集设置".to_string()),
                        }
                    };
                    result.map(|_| {
                        enabled = !enabled;
                        revision += 1;
                        if enabled {
                            next = Instant::now();
                            error.clear();
                        }
                        Reply::Json(json!(enabled))
                    })
                }
                (&Method::Post, "/quit") => {
                    quit = true;
                    Ok(Reply::Json(json!(true)))
                }
                (&Method::Post, "/ultra") => {
                    let mut input = String::new();
                    if req.body_length().is_some_and(|n| n <= MAX_BODY)
                        && req
                            .as_reader()
                            .take(MAX_BODY as u64 + 1)
                            .read_to_string(&mut input)
                            .is_ok()
                        && input.len() <= MAX_BODY
                    {
                        models.rolling(&input, now()).map(Reply::Json)
                    } else {
                        Err("输入为空或过大".into())
                    }
                }
                _ => Err("无此操作".into()),
            }
        };
        let (status, body) = match response {
            Ok(Reply::Json(_)) if html => (200, include_str!("../index.html").to_string()),
            Ok(Reply::Json(v)) => (200, v.to_string()),
            Ok(Reply::Raw(body)) => (200, body),
            Err(e) => (400, json!({"error": e}).to_string()),
        };
        let mime = if html && status == 200 {
            "text/html; charset=utf-8"
        } else {
            "application/json; charset=utf-8"
        };
        let mut reply = Response::from_string(body).with_status_code(status);
        for (name, value) in [
            ("Content-Type", mime),
            ("Cache-Control", "no-store"),
            ("X-Frame-Options", "DENY"),
            ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "no-referrer"),
            (
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; connect-src 'self'; base-uri 'none'",
            ),
        ] {
            reply.add_header(Header::from_bytes(name.as_bytes(), value.as_bytes()).unwrap());
        }
        let _ = req.respond(reply);
        if quit {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed_at(text: &str) -> Value {
        let stamp = parse_stamp(text).unwrap();
        let days: Vec<_> = (1..=7)
            .map(|i| {
                json!({
                    "date": (stamp.date() + Duration::days(i)).format("%Y-%m-%d").to_string(),
                    "tree": vec![0.0; 24],
                    "spline": vec![0.0; 24],
                    "speed": vec![1.0; 24]
                })
            })
            .collect();
        json!({"received": text, "days": days})
    }

    #[test]
    fn snapshot_freshness_and_shape_checks() {
        let now = parse_stamp("2026-12-19 22:00:00").unwrap();
        let fresh = feed_at("2026-12-19 20:00:00");
        assert!(valid_feed(&fresh));
        assert!(!due_at(&fresh, now));
        assert!(!expired_at(&fresh, now));
        let old = feed_at("2026-12-19 15:59:59");
        assert!(due_at(&old, now));
        assert!(expired_at(&old, now));
        let future = feed_at("2026-12-19 22:00:01");
        assert!(due_at(&future, now));
        let yesterday = feed_at("2026-12-18 23:00:00");
        assert!(due_at(&yesterday, now));
        assert!(due_at(&Value::Null, now));
        assert!(!expired_at(&Value::Null, now));
        let mut corrupt = fresh.clone();
        corrupt["days"][0]["tree"].as_array_mut().unwrap().pop();
        assert!(!valid_feed(&corrupt));
        assert!(due_at(&corrupt, now));
        assert_eq!(age_at("not-a-time", now), i64::MAX);
        assert_eq!(age_at("2026-12-19 21:00:00", now), 3600);
    }

    #[test]
    fn loopback_requests_require_exact_host_and_post_origin() {
        let host = "127.0.0.1:5123";
        let origin = "http://127.0.0.1:5123";
        assert!(authorized(
            &Method::Get,
            Some(host),
            None,
            None,
            host,
            origin
        ));
        assert!(authorized(
            &Method::Post,
            Some(host),
            Some(origin),
            Some("text/plain"),
            host,
            origin
        ));
        assert!(!authorized(
            &Method::Get,
            Some("evil.test"),
            None,
            None,
            host,
            origin
        ));
        assert!(!authorized(
            &Method::Post,
            Some(host),
            Some("http://evil.test"),
            Some("text/plain"),
            host,
            origin
        ));
        assert!(!authorized(
            &Method::Post,
            Some(host),
            Some(origin),
            Some("application/json"),
            host,
            origin
        ));
        assert!(!authorized(
            &Method::Post,
            Some(host),
            None,
            None,
            host,
            origin
        ));
    }

    #[test]
    fn state_body_serialization_keeps_contract_and_revision() {
        let at = parse_stamp("2026-12-19 22:00:00").unwrap();
        let feed = feed_at("2026-12-19 20:00:00");
        let obs = Ok(json!({"issue": "2026-12-19 21:50:00", "tree": [1.0]}));
        let body: Value =
            serde_json::from_str(&state_json(&feed, true, false, "", at, &obs, 7)).unwrap();
        assert_eq!(body["revision"], 7);
        assert_eq!(body["enabled"], true);
        assert_eq!(body["busy"], false);
        assert_eq!(body["expired"], false);
        assert_eq!(body["now"], "2026-12-19 22:00:00");
        assert_eq!(body["ultra"]["tree"][0], 1.0);
        assert!(body["reason"].is_null());
        let failed: Value = serde_json::from_str(&state_json(
            &Value::Null,
            false,
            true,
            "气象下载失败",
            at,
            &Err("等待实测".to_string()),
            8,
        ))
        .unwrap();
        assert_eq!(failed["revision"], 8);
        assert!(failed["week"].is_null());
        assert!(failed["ultra"].is_null());
        assert_eq!(failed["reason"], "等待实测");
        assert_eq!(failed["error"], "气象下载失败");
    }

    #[test]
    fn scada_stamp_tracks_file_presence_and_size() {
        let dir = env::temp_dir().join(format!(
            "wind-atlas-stamp-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).unwrap();
        assert!(scada_stamp(&dir).is_none());
        fs::write(dir.join("scada.csv"), "time,power_mw\n").unwrap();
        let first = scada_stamp(&dir).unwrap();
        assert_eq!(first.len, 14);
        fs::write(
            dir.join("scada.csv"),
            "time,power_mw\n2026-12-19 22:00,18.0\n",
        )
        .unwrap();
        let second = scada_stamp(&dir).unwrap();
        assert_ne!(first, second);
        assert_eq!(second.len, first.len + 22);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cli_at_accepts_seconds_and_minutes() {
        assert_eq!(
            parse_stamp("2026-12-19 22:00:00"),
            parse_stamp("2026-12-19 22:00")
        );
        assert!(parse_stamp("2026-12-19").is_none());
        assert!(cli_value(&["--week".into(), "x".into()], "--at")
            .unwrap()
            .is_none());
        assert!(cli_value(&["--week".into(), "--at".into()], "--at").is_err());
    }
}
