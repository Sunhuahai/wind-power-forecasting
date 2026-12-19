"""Reproducible WindDesk UI/server performance benchmark (Linux Chromium equivalent).

Measures a packaged WindDesk sidecar fallback (no project `windpower` import) at
1366x768 with Playwright Chromium: server cold start, cold/warm UI readiness,
idle requests/CPU/heap, replay and sidebar interactions, chart pointer motion,
concurrent replay requests, first/repeat/concurrent portable inference, server
RSS/threads, and local package ZIP sizes.

Usage:
  uv run --offline --with playwright python scripts/benchmark_winddesk.py \
      --output runs/winddesk15/bench/baseline.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATE = ROOT / "runs/winddesk15/champion_package/champion_candidate"
DEFAULT_CHROME = "/opt/google/chrome/chrome"
VIEWPORT = {"width": 1366, "height": 768}
DELIVERY = ROOT / "周进展/2026-W51（12-14～12-20）/归档/本地交付"
PACKAGES = [
    "WindDesk-Tauri-OriginalStyle-win-x64-Perf.zip",
    "WindDesk-Tauri-WebStyle-win-x64-Perf.zip",
    "WindDesk-Champion-compat-win-x64-Perf.zip",
    "WindDesk-Champion-source-Perf.zip",
]

LAUNCHER = r'''
import subprocess, fcntl, os, runpy, sys, types
sys.modules['msvcrt'] = types.SimpleNamespace(
    LK_NBLCK=fcntl.LOCK_EX | fcntl.LOCK_NB,
    locking=lambda fd, mode, n: fcntl.lockf(fd, mode, n))
sys.path.insert(0, os.getcwd())
import atlas.winddesk_extension as ext
ext._champion_module = lambda: None
runpy.run_path('server.py', run_name='__main__')
'''


def read_proc_ticks(pid: int) -> tuple[int, int]:
    parts = Path(f"/proc/{pid}/stat").read_text().split()
    return int(parts[13]), int(parts[14])


def read_rss_kb(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


def read_threads(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("Threads:"):
            return int(line.split()[1])
    return 0


def http_json(url: str, payload: dict | None = None, timeout: float = 30.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
        parts = urllib.parse.urlsplit(url)
        headers["Origin"] = f"{parts.scheme}://{parts.netloc}"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        return json.loads(raw), len(raw)


def start_server(candidate: Path, work: Path):
    env = os.environ.copy()
    env["LOCALAPPDATA"] = str(work / "localappdata")
    env["WIND_ATLAS_PROJECT_ROOT"] = str(work / "jobs")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    (work / "localappdata").mkdir(parents=True, exist_ok=True)
    (work / "jobs").mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "-c", LAUNCHER, "--demo", "--no-browser", "--port", "0"],
        cwd=candidate, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    url = None
    line = ""
    deadline = time.perf_counter() + 30
    while time.perf_counter() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited early: {proc.returncode}")
            continue
        words = line.split()
        for word in words:
            if word.startswith("http://127.0.0.1:"):
                url = word.rstrip("/")
                break
        if url:
            break
    if not url:
        proc.kill()
        raise RuntimeError(f"Server did not announce URL: {line!r}")
    # Wait until the first API request succeeds.
    while True:
        try:
            _, _ = http_json(url + "/api/workspace", timeout=5)
            break
        except Exception:
            if time.perf_counter() > deadline:
                proc.kill()
                raise
            time.sleep(0.02)
    ready_s = time.perf_counter() - started
    # Drain server stdout/stderr continuously so request logs never fill the pipe
    # and block the single sidecar process.
    def drain():
        try:
            for _ in proc.stdout:
                pass
        except Exception:
            pass
    threading.Thread(target=drain, name="server-log-drain", daemon=True).start()
    return proc, url, ready_s


def wait_ready(page, style: str, timeout: int = 30000):
    if style == "web":
        page.wait_for_function(
            "() => document.querySelectorAll('#stats .stat').length >= 3 && "
            "document.querySelector('#chart') !== null && "
            "document.querySelector('#chart').children.length > 0 && "
            "document.querySelector('#badge') && !document.querySelector('#badge').textContent.includes('载入') && "
            "/^\\d{4}-\\d{2}-\\d{2}/.test((document.querySelector('#title') || {}).textContent || '')",
            timeout=timeout, polling=5,
        )
    else:
        page.wait_for_function(
            "() => document.querySelectorAll('#nav a').length >= 12 && "
            "document.querySelector('#runBar') && !document.querySelector('#runBar').hidden && "
            "document.querySelectorAll('#championInline .ci-card').length >= 3 && "
            "document.querySelectorAll('#fleet button').length >= 10 && "
            "document.querySelector('#chart svg') !== null && "
            "document.querySelector('#jobCards') && document.querySelector('#jobCards').children.length >= 4 && "
            "(document.querySelector('#sourceTag') || {}).textContent && "
            "!document.querySelector('#sourceTag').textContent.includes('历史回放')",
            timeout=timeout, polling=5,
        )


def page_ready_metrics(page):
    return page.evaluate(
        """() => {
            const entries = performance.getEntriesByType('resource');
            return {
                now: performance.now(),
                dcl: (performance.getEntriesByType('navigation')[0] || {}).domContentLoadedEventEnd ?? null,
                load: (performance.getEntriesByType('navigation')[0] || {}).loadEventEnd ?? null,
                fcp: (performance.getEntriesByType('paint').find(x => x.name === 'first-contentful-paint') || {}).startTime ?? null,
                heap: performance.memory ? performance.memory.usedJSHeapSize : null,
                resources: entries.length,
                transfer_bytes: entries.reduce((sum, e) => sum + (e.transferSize || 0), 0),
                decoded_bytes: entries.reduce((sum, e) => sum + (e.decodedBodySize || 0), 0),
            };
        }"""
    )


def benchmark_ui(browser, base_url: str, style: str, pid: int, idle_seconds: float = 4.0):
    context = browser.new_context(viewport=VIEWPORT)
    page = context.new_page()
    errors = []
    failed = []
    requests = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("requestfailed", lambda r: failed.append(r.url))
    page.on("request", lambda r: requests.append(r.url))
    url = base_url + ("/atlas.html" if style == "web" else "/")
    result = {"style": style, "viewport": VIEWPORT, "url": url}

    t0 = time.perf_counter()
    page.goto(url, wait_until="domcontentloaded")
    wait_ready(page, style)
    result["cold_wall_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    result["cold_page_metrics"] = page_ready_metrics(page)
    result["cold_heap_bytes"] = result["cold_page_metrics"]["heap"]

    # Warm reload in the same context.
    t0 = time.perf_counter()
    page.reload(wait_until="domcontentloaded")
    wait_ready(page, style)
    result["warm_wall_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    result["warm_page_metrics"] = page_ready_metrics(page)
    result["warm_heap_bytes"] = result["warm_page_metrics"]["heap"]

    # Idle network and idle CPU after settling.
    page.wait_for_timeout(800)
    request_count = len(requests)
    tick0, tick1 = read_proc_ticks(pid)
    started = time.perf_counter()
    page.wait_for_timeout(int(idle_seconds * 1000))
    elapsed = time.perf_counter() - started
    tick2, tick3 = read_proc_ticks(pid)
    clk = os.sysconf("SC_CLK_TCK")
    cpu_s = ((tick2 - tick0) + (tick3 - tick1)) / clk
    result["idle_seconds"] = elapsed
    result["idle_requests"] = len(requests) - request_count
    result["idle_server_cpu_seconds"] = round(cpu_s, 4)
    result["idle_server_cpu_pct"] = round(cpu_s / elapsed * 100, 3)
    result["idle_heap_bytes"] = page.evaluate("performance.memory ? performance.memory.usedJSHeapSize : null")
    result["idle_server_rss_kb"] = read_rss_kb(pid)
    result["idle_server_threads"] = read_threads(pid)

    if style == "web":
        # Task switch (replay fetch + render), date switch, chart pointer motion, matrix pointer motion.
        switch_times = []
        for task, title_part in (("ultra_short", "超短期"), ("day_ahead", "日前"),
                                 ("medium_term", "中期"), ("ultra_short", "超短期"),
                                 ("day_ahead", "日前")):
            t0 = time.perf_counter()
            page.click(f"#nav button[data-task={task}]")
            page.wait_for_function(
                "(part) => { const t = (document.querySelector('#title') || {}).textContent || '';"
                " const b = (document.querySelector('#badge') || {}).textContent || '';"
                " return t.includes(part) && /^\\d{4}-\\d{2}-\\d{2}/.test(t) && !b.includes('载入'); }",
                arg=title_part, timeout=15000, polling=5,
            )
            switch_times.append(round((time.perf_counter() - t0) * 1000, 2))
        result["web_task_switch_ms"] = switch_times
        result["web_task_switch_mean_ms"] = round(statistics.mean(switch_times), 2)
        result["web_task_switch_warm_repeat_ms"] = round(
            statistics.mean([switch_times[3], switch_times[4]]), 2)
        # Date change on the currently loaded replay (JS handler cost, median of three).
        date_times = []
        for _ in range(3):
            value = page.evaluate(
                """() => {
                    const sel = document.getElementById('choice');
                    const current = sel.selectedIndex;
                    const target = current > 0 ? current - 1 : 1;
                    if (target < 0 || target >= sel.options.length) return null;
                    sel.selectedIndex = target;
                    const t0 = performance.now();
                    sel.dispatchEvent(new Event('change', {bubbles: true}));
                    return performance.now() - t0;
                }"""
            )
            if value is not None:
                date_times.append(round(value, 2))
        result["web_date_switch_ms"] = round(statistics.median(date_times), 2) if date_times else None
        result["web_date_switch_samples_ms"] = date_times
        # Pointer motion handler cost measured in-page (120 synthetic pointer moves).
        result["web_plot_pointer_120_ms"] = round(page.evaluate(
            """() => {
                const plot = document.getElementById('plot');
                const box = plot.getBoundingClientRect();
                const t0 = performance.now();
                for (let i = 0; i < 120; i++) {
                    const x = box.left + (box.width - 20) * (i % 60) / 59 + 10;
                    const y = box.top + box.height / 2;
                    plot.dispatchEvent(new PointerEvent('pointermove', {clientX: x, clientY: y, bubbles: true}));
                }
                return performance.now() - t0;
            }"""
        ), 2)
        result["web_matrix_pointer_60_ms"] = round(page.evaluate(
            """() => {
                const grid = document.querySelector('#matrix .heat');
                if (!grid) return null;
                const cells = [...grid.querySelectorAll('i')];
                const t0 = performance.now();
                for (let i = 0; i < 60; i++) {
                    const cell = cells[i % cells.length];
                    cell.dispatchEvent(new PointerEvent('pointermove', {bubbles: true}));
                }
                return performance.now() - t0;
            }"""
        ) or 0, 2)
    else:
        nav_times = []
        for href, title in (("#forecast", "功率预测"), ("#dashboard", "综合驾驶舱"),
                            ("#settings", "系统设置"), ("#forecast", "功率预测"),
                            ("#dashboard", "综合驾驶舱")):
            t0 = time.perf_counter()
            page.click(f'#nav a[href="{href}"]')
            page.wait_for_function("(t) => document.querySelector('#title').textContent.includes(t)",
                                   arg=title, timeout=15000, polling=5)
            nav_times.append(round((time.perf_counter() - t0) * 1000, 2))
        result["original_sidebar_nav_ms"] = nav_times
        result["original_sidebar_nav_mean_ms"] = round(statistics.mean(nav_times), 2)
        # Original chart pointer handler cost if present.
        result["original_chart_pointer_120_ms"] = round(page.evaluate(
            """() => {
                const chart = document.getElementById('chart');
                if (!chart) return null;
                const box = chart.getBoundingClientRect();
                const t0 = performance.now();
                for (let i = 0; i < 120; i++) {
                    chart.dispatchEvent(new PointerEvent('pointermove', {clientX: box.left + i, clientY: box.top + 10, bubbles: true}));
                }
                return performance.now() - t0;
            }"""
        ) or 0, 2)

    result["errors"] = errors
    result["failed_requests"] = failed
    result["request_count"] = len(requests)
    result["final_heap_bytes"] = page.evaluate("performance.memory ? performance.memory.usedJSHeapSize : null")
    result["final_server_rss_kb"] = read_rss_kb(pid)
    result["final_server_threads"] = read_threads(pid)
    # Let any in-flight local request finish before closing the page; aborting a
    # POST mid-body would otherwise exercise the server's disconnect behavior
    # rather than steady-state UI performance.
    page.wait_for_timeout(400)
    context.close()
    return result


def run_inference(base_url: str, task: str, target_day: str, poll: float = 0.005) -> dict:
    started = time.perf_counter()
    submit, _ = http_json(base_url + "/api/atlas",
                          {"action": "champion_infer", "task": task, "target_day": target_day})
    job_id = submit["job_id"]
    polls = 0
    while True:
        status, _ = http_json(base_url + "/api/atlas", {"action": "champion_job", "job_id": job_id})
        polls += 1
        if status["state"] in ("done", "error"):
            break
        if time.perf_counter() - started > 60:
            raise TimeoutError(f"Job timeout {task} {target_day}")
        time.sleep(poll)
    elapsed = time.perf_counter() - started
    if status["state"] != "done":
        raise RuntimeError(f"Inference failed {task} {target_day}: {status}")
    comparison = status.get("comparison") or {}
    result = status.get("result") or {}
    return {
        "task": task, "target_day": target_day, "wall_ms": round(elapsed * 1000, 2),
        "polls": polls, "rows": result.get("rows"), "mode": comparison.get("mode"),
        "max_abs_diff_kw": comparison.get("max_abs_diff_kw"),
        "series_len": len((result.get("series") or {}).get("values_mw") or []),
        "leads": result.get("leads"),
    }


def benchmark_api(base_url: str, pid: int):
    out = {"rss_kb_start": read_rss_kb(pid), "threads_start": read_threads(pid)}

    # Replay / metadata latency (single and concurrent local requests).
    for label, payload in (
        ("replay_day", {"action": "replay", "task": "day", "lead": 1}),
        ("replay_ultra", {"action": "replay", "task": "ultra", "lead": 60}),
        ("replay_medium", {"action": "replay", "task": "medium", "lead": 4}),
        ("champions", {"action": "champions"}),
        ("workspace", None),
    ):
        url = base_url + ("/api/atlas" if payload is not None else "/api/workspace")
        t0 = time.perf_counter()
        _, size = http_json(url, payload)
        out[label + "_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        out[label + "_bytes"] = size

    def one_replay(_):
        t0 = time.perf_counter()
        _, size = http_json(base_url + "/api/atlas", {"action": "replay", "task": "ultra", "lead": 60})
        return (time.perf_counter() - t0) * 1000, size

    for workers in (4, 8):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            values = list(pool.map(one_replay, range(workers)))
        latencies = sorted(v[0] for v in values)
        out[f"replay_ultra_concurrent_{workers}"] = {
            "total_ms": round((time.perf_counter() - t0) * 1000, 2),
            "p50_ms": round(latencies[len(latencies) // 2], 2),
            "max_ms": round(latencies[-1], 2),
            "bytes_each": values[0][1],
        }

    # First / repeat inference for all three models and the V7 simulated live issue.
    scenarios = [
        ("ultra_short_fixed", "ultra_short", "2025-10-20"),
        ("day_ahead", "day_ahead", "2026-04-19"),
        ("medium_term", "medium_term", "2026-04-19"),
        ("ultra_short_live", "ultra_short", "2025-10-21"),
    ]
    out["inference"] = {}
    snapshots = {}
    for label, task, day in scenarios:
        first = run_inference(base_url, task, day)
        repeat = run_inference(base_url, task, day)
        third = run_inference(base_url, task, day)
        out["inference"][label] = {"first": first, "repeat": repeat, "third": third}
        snapshots[label] = {"rss_kb": read_rss_kb(pid), "threads": read_threads(pid)}
        out["rss_kb_after_" + label] = snapshots[label]["rss_kb"]
        out["threads_after_" + label] = snapshots[label]["threads"]

    # Concurrent mixed inference (4 jobs in parallel).
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_inference, base_url, task, day)
                   for task, day in (("ultra_short", "2025-10-20"), ("day_ahead", "2026-04-19"),
                                     ("medium_term", "2026-04-19"), ("ultra_short", "2025-10-21"))]
        results = [f.result() for f in futures]
    out["inference_concurrent_4"] = {
        "total_ms": round((time.perf_counter() - t0) * 1000, 2),
        "jobs": results,
    }
    out["rss_kb_end"] = read_rss_kb(pid)
    out["threads_end"] = read_threads(pid)
    return out


def package_sizes():
    result = {}
    for name in PACKAGES:
        path = DELIVERY / name
        if path.is_file():
            import hashlib
            result[name] = {"bytes": path.stat().st_size,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--chrome", default=os.environ.get("CHROME_PATH", DEFAULT_CHROME))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-ui", action="store_true")
    args = parser.parse_args()
    try:
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError:
        print("playwright is required: uv run --with playwright python scripts/benchmark_winddesk.py ...",
              file=sys.stderr)
        return 2
    candidate = args.candidate.resolve()
    work = Path(tempfile.mkdtemp(prefix="winddesk-bench-"))
    proc = None
    browser = None
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "candidate": str(candidate),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "viewport": VIEWPORT,
        "packages": package_sizes(),
    }
    try:
        proc, base_url, ready_s = start_server(candidate, work)
        report["server_pid"] = proc.pid
        report["server_cold_ready_ms"] = round(ready_s * 1000, 2)
        report["rss_kb_cold"] = read_rss_kb(proc.pid)
        report["threads_cold"] = read_threads(proc.pid)
        report["api"] = benchmark_api(base_url, proc.pid)
        if not args.skip_ui:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, executable_path=args.chrome)
                report["ui"] = {
                    "original": benchmark_ui(browser, base_url, "original", proc.pid),
                    "web": benchmark_ui(browser, base_url, "web", proc.pid),
                }
                report["rss_kb_after_ui"] = read_rss_kb(proc.pid)
                report["threads_after_ui"] = read_threads(proc.pid)
                browser.close()
                browser = None
        # Re-run one inference after UI/browser close to detect resource growth.
        report["api_after_ui"] = {
            "ultra_short_repeat_after_ui": run_inference(base_url, "ultra_short", "2025-10-20"),
            "day_ahead_repeat_after_ui": run_inference(base_url, "day_ahead", "2026-04-19"),
            "medium_term_repeat_after_ui": run_inference(base_url, "medium_term", "2026-04-19"),
        }
        report["rss_kb_final"] = read_rss_kb(proc.pid)
        report["threads_final"] = read_threads(proc.pid)
        report["packages_final"] = package_sizes()
    finally:
        if browser is not None:
            try:
                browser.close()
            except Exception:
                pass
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(work, ignore_errors=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
