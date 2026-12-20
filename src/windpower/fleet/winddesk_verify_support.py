"""Reusable server-lifecycle, HTTP polling, masking, energy-parsing, and Playwright
recorder helpers for WindDesk end-to-end verification scripts.

Stdlib-only so it can be imported safely without Playwright installed.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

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


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def http_json(url: str, payload: dict | None = None, timeout: float = 30.0):
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
        parts = url.split("/")
        headers["Origin"] = "/".join(parts[:3])
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def wait_registry_active(base_url: str, task: str, version: str, timeout: float = 10.0) -> None:
    """Poll the registry over HTTP without relying on Playwright's Promise truthiness."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        info = http_json(base_url + "/api/registry")
        if any(p["task"] == task and p["active"] and p["version"] == version for p in info["packages"]):
            return
        time.sleep(0.05)
    raise TimeoutError(f"registry default not restored: {task}={version}")


def start_server(candidate: Path, work: Path, demo: bool = True):
    env = os.environ.copy()
    env["LOCALAPPDATA"] = str(work / "localappdata")
    env["WIND_ATLAS_PROJECT_ROOT"] = str(work / "jobs")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    (work / "localappdata").mkdir(parents=True, exist_ok=True)
    (work / "jobs").mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    command = [sys.executable, "-c", LAUNCHER, "--no-browser", "--port", "0"]
    if demo:
        command.insert(3, "--demo")
    proc = subprocess.Popen(
        command,
        cwd=candidate, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    url = None
    deadline = time.perf_counter() + 30
    while time.perf_counter() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited early: {proc.returncode}")
            continue
        for word in line.split():
            if word.startswith("http://127.0.0.1:"):
                url = word.rstrip("/")
                break
        if url:
            break
    if not url:
        proc.kill()
        raise RuntimeError("Server did not announce its URL")
    while True:
        try:
            http_json(url + "/api/workspace", timeout=5)
            break
        except Exception:
            if time.perf_counter() > deadline:
                proc.kill()
                raise
            time.sleep(0.02)
    ready = time.perf_counter() - started

    def drain():
        try:
            for _ in proc.stdout:
                pass
        except Exception:
            pass

    threading.Thread(target=drain, name="webstyle-server-drain", daemon=True).start()
    return proc, url, ready


def stop_server(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


class Recorder:
    def __init__(self, page, ignore_aborted: bool = False):
        self.console = []
        self.failed = []
        self.http_errors = []
        page.on("console", lambda m: self.console.append((m.type, m.text))
                if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: self.console.append(("pageerror", str(e))))
        page.on("requestfailed", lambda r: self.failed.append((r.url, r.failure))
                if not (ignore_aborted and r.failure == "net::ERR_ABORTED") else None)
        page.on("response", lambda r: self.http_errors.append((r.status, r.url))
                if r.status >= 400 else None)

    def assert_clean(self, label: str) -> None:
        check(not self.console, f"{label}: console/page errors: {self.console[:5]}")
        check(not self.failed, f"{label}: failed requests: {self.failed[:5]}")
        check(not self.http_errors, f"{label}: HTTP errors: {self.http_errors[:5]}")


def set_ui_preference(base_url: str, ui: str = "atlas", atlas_view: str = "console"):
    payload = {"ui": ui, "atlas_view": atlas_view}
    return http_json(base_url.rstrip("/") + "/api/ui-preference", payload)


def get_ui_preference(base_url: str):
    return http_json(base_url.rstrip("/") + "/api/ui-preference")


def wait_preference(base_url: str, ui: str, atlas_view: str | None = None, timeout: float = 5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        pref = get_ui_preference(base_url)
        if pref.get("ui") == ui and (atlas_view is None or pref.get("atlas_view") == atlas_view):
            return pref
        time.sleep(0.04)
    pref = get_ui_preference(base_url)
    check(pref.get("ui") == ui and (atlas_view is None or pref.get("atlas_view") == atlas_view),
          f"preference did not persist: expected {ui}/{atlas_view}, got {pref}")
    return pref


def expected_energy_mwh(series: dict | None) -> float | None:
    if not isinstance(series, dict):
        return None
    hours = series.get("step_hours")
    if hours is None or hours == "":
        minutes = series.get("step_minutes")
        if minutes is None or minutes == "":
            return None
        hours = float(minutes) / 60.0
    else:
        hours = float(hours)
    if not math.isfinite(hours) or hours <= 0:
        return None
    values = [float(v) for v in (series.get("values_mw") or []) if v is not None and v != "" and math.isfinite(float(v))]
    return sum(values) * hours if values else None


def parse_energy_text(text: str, label: str = "电量") -> float | None:
    match = re.search(re.escape(label) + r".*?(\d+(?:\.\d+)?|—)\s*MWh", text, re.S)
    if not match:
        return None
    return None if match.group(1) == "—" else float(match.group(1))


def assert_masked(page, workspace: dict) -> None:
    text = page.locator("body").inner_text()
    banned = [workspace["station"], *workspace["turbines"].keys(), "24.75", "109.75"]
    hits = [value for value in banned if value and value in text]
    check(not hits, f"unmasked demo identifiers found: {hits}")
