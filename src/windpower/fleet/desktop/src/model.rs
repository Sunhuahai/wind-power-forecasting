use chrono::{Duration, NaiveDate, NaiveDateTime};
use serde::Deserialize;
use serde_json::{json, Value};
use std::f64::consts::TAU;

pub type Result<T> = std::result::Result<T, String>;

#[derive(Deserialize)]
#[serde(untagged)]
enum Tree {
    Leaf(f64),
    Branch(usize, f64, Box<Tree>, Box<Tree>),
}

impl Tree {
    fn run(&self, x: &[f64]) -> f64 {
        match self {
            Self::Leaf(v) => *v,
            Self::Branch(i, t, l, r) => {
                if x.get(*i).copied().unwrap_or(f64::NAN) <= *t {
                    l.run(x)
                } else {
                    r.run(x)
                }
            }
        }
    }
}

#[derive(Deserialize)]
struct Spline {
    edges: Vec<f64>,
    pieces: Vec<[f64; 3]>,
    linear: [f64; 4],
}

#[derive(Deserialize)]
pub struct Wind {
    trees: Vec<Tree>,
    spline: Spline,
    cap_kw: f64,
    grid: Option<[f64; 2]>,
    train_end: Option<String>,
}

#[derive(Deserialize)]
pub struct Models {
    day: Wind,
    ultra: Vec<Vec<Tree>>,
    medium: Vec<Wind>,
}

fn round3(v: f64) -> f64 {
    (v * 1000.).round() / 1000.
}

impl Wind {
    fn run(&self, h: usize, u: f64, v: f64) -> [f64; 2] {
        let phase = h as f64 * (TAU / 24.);
        let x = [u.hypot(v), u, v, phase.sin(), phase.cos()];
        let tree = self.trees.iter().map(|t| t.run(&x)).sum::<f64>();
        let s = &self.spline;
        if s.edges.len() < 2 || s.pieces.len() + 1 != s.edges.len() {
            return [f64::NAN, f64::NAN];
        }
        let ws = x[0].clamp(s.edges[0], *s.edges.last().unwrap());
        let i = s.edges[1..].partition_point(|&edge| edge < ws);
        let t = (ws - s.edges[i]) / (s.edges[i + 1] - s.edges[i]);
        let [a, b, c] = s.pieces[i];
        let curve = (a * t + b) * t
            + c
            + s.linear
                .iter()
                .zip(&x[1..])
                .map(|(w, v)| w * v)
                .sum::<f64>();
        let clean = |p: f64| {
            if p.is_finite() {
                round3(p.clamp(0., self.cap_kw) / 1000.)
            } else {
                f64::NAN
            }
        };
        [clean(tree), clean(curve)]
    }
}

#[derive(Deserialize)]
struct Hourly {
    time: Vec<String>,
    wind_speed_100m: Vec<Option<f64>>,
    wind_direction_100m: Vec<Option<f64>>,
}

#[derive(Deserialize)]
struct Feed {
    utc_offset_seconds: i64,
    hourly_units: Value,
    hourly: Hourly,
}

impl Models {
    pub fn grid(&self) -> Result<[f64; 2]> {
        self.day.grid.ok_or_else(|| "模型缺少气象网格".to_string())
    }

    pub fn week(&self, raw: &str, received: NaiveDateTime) -> Result<Value> {
        let feed: Feed = serde_json::from_str(raw).map_err(|_| "气象响应无效")?;
        let h = feed.hourly;
        if feed.utc_offset_seconds != 28800
            || feed
                .hourly_units
                .get("wind_speed_100m")
                .and_then(Value::as_str)
                != Some("m/s")
            || feed
                .hourly_units
                .get("wind_direction_100m")
                .and_then(Value::as_str)
                != Some("°")
            || h.time.len() != 192
            || h.wind_speed_100m.len() != 192
            || h.wind_direction_100m.len() != 192
        {
            return Err("时区、单位或八天覆盖不完整".into());
        }
        let start = received
            .date()
            .and_hms_opt(0, 0, 0)
            .ok_or_else(|| "接收时间无效".to_string())?;
        for (k, stamp) in h.time.iter().enumerate() {
            let expected = (start + Duration::hours(k as i64))
                .format("%Y-%m-%dT%H:%M")
                .to_string();
            if *stamp != expected {
                return Err("气象已过期、错序或跨日".into());
            }
        }
        if self.medium.len() < 6 {
            return Err("中期模型数量不足".into());
        }
        let mut week = Vec::with_capacity(7);
        for d in 1..=7 {
            let mut tree = Vec::with_capacity(24);
            let mut spline = Vec::with_capacity(24);
            let mut speed = Vec::with_capacity(24);
            for i in 0..24 {
                let k = 24 * d + i;
                let ws = h.wind_speed_100m[k]
                    .filter(|v| v.is_finite() && (0.0..=150.0).contains(v))
                    .ok_or("风速无效")?;
                let angle = h.wind_direction_100m[k]
                    .filter(|v| v.is_finite() && (0.0..=360.0).contains(v))
                    .ok_or("风向无效")?
                    .to_radians();
                let m = if d == 1 {
                    &self.day
                } else {
                    &self.medium[d - 1]
                };
                let [a, b] = m.run(i, -ws * angle.sin(), -ws * angle.cos());
                if !a.is_finite() || !b.is_finite() {
                    return Err("模型输出无效".into());
                }
                tree.push(a);
                spline.push(b);
                speed.push(ws);
            }
            week.push(json!({
                "date": &h.time[d * 24][..10],
                "tree": tree,
                "spline": spline,
                "speed": speed
            }));
        }
        Ok(json!({"received": received.to_string(), "days": week}))
    }

    pub fn rolling(&self, csv: &str, now: NaiveDateTime) -> Result<Value> {
        let train_end = self
            .day
            .train_end
            .as_deref()
            .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok())
            .ok_or_else(|| "模型缺少训练截止日期".to_string())?;
        let mut lines = csv.trim_start_matches('\u{feff}').lines();
        if lines.next().map(str::trim) != Some("time,power_mw") {
            return Err("首行须为 time,power_mw".into());
        }
        let mut samples: Vec<(NaiveDateTime, f64)> = Vec::new();
        for line in lines.filter(|s| !s.trim().is_empty()) {
            let (t, v) = line.split_once(',').ok_or("需要两列 CSV")?;
            let time = NaiveDateTime::parse_from_str(t.trim(), "%Y-%m-%d %H:%M")
                .map_err(|_| "请使用北京时间 YYYY-MM-DD HH:MM")?;
            if time > now || time.and_utc().timestamp().rem_euclid(600) != 0 {
                return Err("时间必须对齐十分钟且不晚于当前时间".into());
            }
            if samples
                .last()
                .is_some_and(|(prev, _)| time - *prev != Duration::minutes(10))
            {
                return Err("时间必须连续且严格递增".into());
            }
            let mw = v.trim().parse::<f64>().map_err(|_| "功率必须为 MW 数值")?;
            if !mw.is_finite() || !(0.0..=52.16).contains(&mw) {
                return Err("功率超出 0–52.16 MW".into());
            }
            samples.push((time, mw));
        }
        if samples.len() < 12 {
            return Err("至少需要 12 条连续十分钟数据".into());
        }
        let rows = &samples[samples.len() - 12..];
        let issue = rows[11].0;
        if rows[0].0.date() <= train_end {
            return Err("实测与训练期重叠".into());
        }
        let x: Vec<_> = rows.iter().map(|s| s.1).collect();
        if self.ultra.len() < 24 {
            return Err("超短期模型数量不足".into());
        }
        let tree: Vec<_> = self
            .ultra
            .iter()
            .map(|ts| round3(ts.iter().map(|t| t.run(&x)).sum::<f64>().clamp(0., 52.16)))
            .collect();
        let stamps: Vec<_> = (1..=24)
            .map(|i| {
                (issue + Duration::minutes(10 * i))
                    .format("%m-%d %H:%M")
                    .to_string()
            })
            .collect();
        Ok(json!({
            "issue": issue.to_string(),
            "tree": tree,
            "last": x[11],
            "times": stamps
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wind(leaf: f64, train_end: &str) -> Value {
        json!({
            "trees": [leaf, [0, 1.0, 2.0, 3.0]],
            "spline": {"edges": [0.0, 2.0, 4.0], "pieces": [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], "linear": [0.0, 0.0, 0.0, 0.0]},
            "cap_kw": 5000.0,
            "grid": [24.5, 109.5],
            "train_end": train_end
        })
    }

    fn models() -> Models {
        let medium: Vec<_> = (0..7).map(|i| wind(0.1 * i as f64, "2025-10-18")).collect();
        let ultra: Vec<_> = (1..=24)
            .map(|step| vec![json!(step as f64 / 10.0)])
            .collect();
        serde_json::from_value(json!({
            "day": wind(0.6, "2025-10-18"),
            "medium": medium,
            "ultra": ultra
        }))
        .unwrap()
    }

    fn feed(received: NaiveDateTime, ws: f64, dir: f64) -> String {
        let start = received.date().and_hms_opt(0, 0, 0).unwrap();
        let times: Vec<_> = (0..192)
            .map(|k| {
                (start + Duration::hours(k))
                    .format("%Y-%m-%dT%H:%M")
                    .to_string()
            })
            .collect();
        json!({
            "utc_offset_seconds": 28800,
            "hourly_units": {"time": "iso8601", "wind_speed_100m": "m/s", "wind_direction_100m": "°"},
            "hourly": {
                "time": times,
                "wind_speed_100m": vec![Some(ws); 192],
                "wind_direction_100m": vec![Some(dir); 192]
            }
        })
        .to_string()
    }

    #[test]
    fn week_matches_compact_tree_and_spline() {
        let received =
            NaiveDateTime::parse_from_str("2026-12-19 20:00:00", "%Y-%m-%d %H:%M:%S").unwrap();
        let out = models().week(&feed(received, 10.0, 0.0), received).unwrap();
        let days = out["days"].as_array().unwrap();
        assert_eq!(days.len(), 7);
        assert_eq!(days[0]["date"], "2026-12-20");
        assert_eq!(days[6]["date"], "2026-12-26");
        assert_eq!(days[0]["tree"].as_array().unwrap().len(), 24);
        assert_eq!(days[0]["speed"][0], 10.0);
        // Direction 0 => u = 0, v = -10; speed 10 falls in the second spline piece (value 1 kW).
        assert_eq!(days[0]["spline"][0], 0.001);
        // Day model leaf 0.6 + branch 3.0 (x[0]=10 > 1) = 3.6 kW.
        assert_eq!(days[0]["tree"][0], 0.004);
        // D+2 uses medium[1] = 0.1 + 3.0 = 3.1 kW.
        assert_eq!(days[1]["tree"][0], 0.003);
    }

    #[test]
    fn week_rejects_bad_units_order_and_time() {
        let received =
            NaiveDateTime::parse_from_str("2026-12-19 20:00:00", "%Y-%m-%d %H:%M:%S").unwrap();
        let valid = feed(received, 10.0, 0.0);
        let m = models();
        let mut bad: Value = serde_json::from_str(&valid).unwrap();
        bad["utc_offset_seconds"] = json!(0);
        assert!(m.week(&bad.to_string(), received).is_err());
        let mut bad: Value = serde_json::from_str(&valid).unwrap();
        bad["hourly_units"]["wind_speed_100m"] = json!("km/h");
        assert!(m.week(&bad.to_string(), received).is_err());
        let mut bad: Value = serde_json::from_str(&valid).unwrap();
        bad["hourly"]["time"].as_array_mut().unwrap().swap(30, 31);
        assert!(m.week(&bad.to_string(), received).is_err());
        assert!(m.week(&valid, received + Duration::days(1)).is_err());
        let mut bad: Value = serde_json::from_str(&valid).unwrap();
        bad["hourly"]["wind_speed_100m"][30] = json!(None::<f64>);
        assert!(m.week(&bad.to_string(), received).is_err());
        let mut bad: Value = serde_json::from_str(&valid).unwrap();
        bad["hourly"]["wind_direction_100m"][30] = json!(361.0);
        assert!(m.week(&bad.to_string(), received).is_err());
        let mut bad: Value = serde_json::from_str(&valid).unwrap();
        bad["hourly"]["time"].as_array_mut().unwrap().pop();
        assert!(m.week(&bad.to_string(), received).is_err());
    }

    fn csv(rows: &[(NaiveDateTime, f64)]) -> String {
        let mut text = String::from("time,power_mw\n");
        for (t, v) in rows {
            text.push_str(&format!("{},{}\n", t.format("%Y-%m-%d %H:%M"), v));
        }
        text
    }

    #[test]
    fn rolling_uses_trailing_window_and_emits_24_steps() {
        let now =
            NaiveDateTime::parse_from_str("2026-12-20 02:05:00", "%Y-%m-%d %H:%M:%S").unwrap();
        let end =
            NaiveDateTime::parse_from_str("2026-12-20 02:00:00", "%Y-%m-%d %H:%M:%S").unwrap();
        let rows: Vec<_> = (0..14)
            .map(|i| (end - Duration::minutes(10 * (13 - i)), 10.0 + i as f64))
            .collect();
        let out = models().rolling(&csv(&rows), now).unwrap();
        assert_eq!(out["issue"], "2026-12-20 02:00:00");
        assert_eq!(out["last"], 23.0);
        assert_eq!(out["tree"][0], 0.1);
        assert_eq!(out["tree"][23], 2.4);
        assert_eq!(out["times"][0], "12-20 02:10");
        assert_eq!(out["times"][23], "12-20 06:00");
        let with_bom = format!("\u{feff}{}", csv(&rows).replace('\n', "\r\n"));
        assert_eq!(models().rolling(&with_bom, now).unwrap()["last"], 23.0);
    }

    #[test]
    fn rolling_rejects_invalid_inputs() {
        let now =
            NaiveDateTime::parse_from_str("2026-12-20 02:05:00", "%Y-%m-%d %H:%M:%S").unwrap();
        let end =
            NaiveDateTime::parse_from_str("2026-12-20 02:00:00", "%Y-%m-%d %H:%M:%S").unwrap();
        let valid: Vec<_> = (0..12)
            .map(|i| (end - Duration::minutes(10 * (11 - i)), 20.0))
            .collect();
        let m = models();
        assert!(m.rolling("time,power\n", now).is_err());
        assert!(m.rolling(&csv(&valid[1..]), now).is_err());
        let mut gap = valid.clone();
        gap[5].0 += Duration::minutes(10);
        assert!(m.rolling(&csv(&gap), now).is_err());
        let mut reversed = valid.clone();
        reversed.swap(3, 4);
        assert!(m.rolling(&csv(&reversed), now).is_err());
        let mut off_grid = valid.clone();
        off_grid[11].0 += Duration::minutes(1);
        assert!(m.rolling(&csv(&off_grid), now).is_err());
        let mut future = valid.clone();
        future[11].0 =
            NaiveDateTime::parse_from_str("2026-12-20 02:20:00", "%Y-%m-%d %H:%M:%S").unwrap();
        assert!(m.rolling(&csv(&future), now).is_err());
        let mut too_high = valid.clone();
        too_high[11].1 = 52.17;
        assert!(m.rolling(&csv(&too_high), now).is_err());
        let mut nan = valid.clone();
        nan[11].1 = f64::NAN;
        assert!(m.rolling(&csv(&nan), now).is_err());
        let old_end =
            NaiveDateTime::parse_from_str("2025-10-18 02:00:00", "%Y-%m-%d %H:%M:%S").unwrap();
        let old: Vec<_> = (0..12)
            .map(|i| (old_end - Duration::minutes(10 * (11 - i)), 20.0))
            .collect();
        assert!(m.rolling(&csv(&old), now).is_err());
    }

    #[test]
    fn grid_is_required() {
        let m = models();
        assert_eq!(m.grid().unwrap(), [24.5, 109.5]);
        let medium: Vec<_> = (0..7).map(|i| wind(0.1 * i as f64, "2025-10-18")).collect();
        let ultra: Vec<_> = (1..=24)
            .map(|step| vec![json!(step as f64 / 10.0)])
            .collect();
        let mut day = wind(0.6, "2025-10-18");
        day["grid"] = Value::Null;
        let missing: Models =
            serde_json::from_value(json!({"day": day, "medium": medium, "ultra": ultra})).unwrap();
        assert!(missing.grid().is_err());
    }
}
