"""End-to-end WindDesk WebStyle full-feature regression (Linux Chromium equivalent).

Starts the packaged candidate sidecar in an isolated temporary workspace and
checks all 12 WindDesk pages, the unified black avionics layout at
1366x768 / 1093x614 / 911x512, demo masking, navigation/controls without
clipping, and real interactions for replay, batches, exports, imports,
validation/review pages, model management, backup/restore/shutdown and
portable champion inference (V7 fixed/live, V38, V33).

Run from the repository root:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --offline --with playwright \
      python scripts/verify_winddesk_webstyle.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATE = ROOT / "runs/winddesk15/champion_package/champion_candidate"
DEFAULT_OUTPUT = ROOT / "runs/winddesk15/bench/webstyle_full_verify.json"
DEFAULT_SCREENSHOTS = ROOT / "runs/winddesk15/screenshots"
DEFAULT_CANDIDATE_MODELS = ROOT / "runs/winddesk15/original/候选模型"
CANDIDATE_MODEL_NAMES = ("day-R3.wdmodel", "ET-Local-R2.wdmodel", "ultra-R3.wdmodel", "XGB-Residual-R2.wdmodel")
DEFAULT_CHROME = "/opt/google/chrome/chrome"
VIEWPORTS = ((1366, 768), (1093, 614), (911, 512))
PAGE_ORDER = ("dashboard", "forecast", "analysis", "auto", "gx", "stage15",
              "month14", "lab", "units", "data", "models", "settings")
NAV_LABELS = {
    "dashboard": "综合驾驶舱", "forecast": "功率预测", "analysis": "批次对比",
    "auto": "自动运行", "gx": "广西考核", "stage15": "双目标验证",
    "month14": "整月验证", "lab": "模型评估", "units": "风机管理",
    "data": "数据管理", "models": "模型管理", "settings": "系统设置",
}
PAGE_READY = {
    "dashboard": "document.body.dataset.page==='dashboard' && document.querySelector('#chart svg') && document.querySelectorAll('#fleet button').length>=10 && document.querySelectorAll('#championInline .ci-card').length>=3",
    "forecast": "document.body.dataset.page==='forecast' && document.querySelector('#chart svg') && document.querySelectorAll('#fleet button').length>=10 && document.querySelectorAll('#championInline .ci-card').length>=3",
    "analysis": "document.body.dataset.page==='analysis' && (document.querySelector('#found')?.textContent||'').includes('个批次') && document.querySelector('#pickList')",
    "auto": "document.body.dataset.page==='auto' && document.querySelectorAll('#jobCards > div').length>=4",
    "gx": "document.body.dataset.page==='gx' && document.querySelectorAll('#gxBody .liveStats > div').length>=4",
    "stage15": "document.body.dataset.page==='stage15' && document.querySelectorAll('#result15 .liveStats > div').length>=4",
    "month14": "document.body.dataset.page==='month14' && document.querySelectorAll('#mResult .liveStats > div').length>=4",
    "lab": "document.body.dataset.page==='lab' && document.querySelectorAll('#trialBody .liveStats > div').length>=4",
    "units": "document.body.dataset.page==='units' && document.querySelectorAll('#unitList tbody tr').length>=10",
    "data": "document.body.dataset.page==='data' && document.querySelectorAll('#records tbody tr').length>0 && (document.querySelector('#inventory')?.textContent||'').includes('本机数据')",
    "models": "document.body.dataset.page==='models' && document.querySelectorAll('#modelList tbody tr').length>=2",
    "settings": "document.body.dataset.page==='settings' && !document.querySelector('#safety')?.hidden && (document.querySelector('#system')?.textContent||'').length>0",
}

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


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def http_json(url: str, payload: dict | None = None, timeout: float = 30.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
        parts = url.split("/")
        headers["Origin"] = "/".join(parts[:3])
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def wait_registry_active(base_url: str, task: str, version: str, timeout: float = 10.0):
    """Poll the registry over HTTP without relying on Playwright's Promise truthiness."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        info = http_json(base_url + "/api/registry")
        if any(p["task"] == task and p["active"] and p["version"] == version
               for p in info["packages"]):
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


class Recorder:
    def __init__(self, page, ignore_aborted=False):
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

    def assert_clean(self, label):
        check(not self.console, f"{label}: console/page errors: {self.console[:5]}")
        check(not self.failed, f"{label}: failed requests: {self.failed[:5]}")
        check(not self.http_errors, f"{label}: HTTP errors: {self.http_errors[:5]}")


def wait_boot(page, timeout=30000):
    page.wait_for_function(
        "() => document.querySelectorAll('#nav a').length>=12 && "
        "document.querySelectorAll('#championInline .ci-card').length>=3 && "
        "document.querySelector('#waBadge') && !document.querySelector('#waBadge').textContent.includes('加载') && "
        "document.body.dataset.uiReady==='1'",
        timeout=timeout,
    )


def set_ui_preference(base_url, ui="atlas", atlas_view="console"):
    payload = {"ui": ui, "atlas_view": atlas_view}
    return http_json(base_url.rstrip("/") + "/api/ui-preference", payload)


def get_ui_preference(base_url):
    return http_json(base_url.rstrip("/") + "/api/ui-preference")


def wait_preference(base_url, ui, atlas_view=None, timeout=5.0):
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


def wait_page(page, key, timeout=30000):
    page.wait_for_function(f"() => {PAGE_READY[key]}", timeout=timeout)
    page.wait_for_timeout(120)


def assert_masked(page, workspace):
    text = page.locator("body").inner_text()
    banned = [workspace["station"], *workspace["turbines"].keys(), "24.75", "109.75"]
    hits = [value for value in banned if value and value in text]
    check(not hits, f"unmasked demo text on {page.url}: {hits[:4]}")


def audit_page(page, key):
    return page.evaluate(
        """(key) => {
          const vw = innerWidth;
          const visible = el => {
            const r = el.getBoundingClientRect(), s = getComputedStyle(el);
            return r.width > 1 && r.height > 1 && s.display !== 'none' && s.visibility !== 'hidden';
          };
          const nav = document.querySelector('#nav');
          const navRect = nav.getBoundingClientRect();
          const navLinks = [...nav.querySelectorAll('a')];
          const navBad = navLinks.filter(a => {
            const r = a.getBoundingClientRect();
            return !visible(a) || r.left < -0.5 || r.right > vw + 0.5 ||
              r.right > navRect.right + 0.5 || r.bottom > navRect.bottom + 0.5;
          }).map(a => [a.textContent.trim(), Math.round(a.getBoundingClientRect().left), Math.round(a.getBoundingClientRect().right)]);
          const badControls = [];
          for (const el of document.querySelectorAll('main button, main select, main input, main textarea, main a')) {
            if (!visible(el)) continue;
            if (el.closest('.scroll') || el.closest('details:not([open])')) continue;
            const r = el.getBoundingClientRect();
            if (r.left < -0.5 || r.right > vw + 0.5) {
              badControls.push([el.tagName, el.id || String(el.className).slice(0, 24), Math.round(r.left), Math.round(r.right)]);
            }
          }
          const light = [];
          for (const el of document.querySelectorAll('body *')) {
            if (!visible(el)) continue;
            const s = getComputedStyle(el);
            const m = s.backgroundColor.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/);
            if (!m) continue;
            const [r, g, b] = [+m[1], +m[2], +m[3]];
            const a = m[4] === undefined ? 1 : +m[4];
            if (a > 0.45 && (r + g + b) / 3 > 180) {
              light.push([el.tagName, el.id || String(el.className).slice(0, 26), s.backgroundColor]);
            }
          }
          const active = (document.querySelector('#nav a.selected') || {}).getAttribute
            ? document.querySelector('#nav a.selected').getAttribute('href') : null;
          return {
            page: document.body.dataset.page,
            title: (document.querySelector('#title') || {}).textContent || '',
            navCount: navLinks.length,
            navLabels: navLinks.map(a => a.textContent.trim()),
            active,
            navHeight: Math.round(navRect.height),
            navBad,
            badControls: badControls.slice(0, 12),
            light: light.slice(0, 12),
            scrollWidth: document.documentElement.scrollWidth,
            bodyWidth: document.body.scrollWidth,
            innerWidth: vw,
            bodyBackground: getComputedStyle(document.body).backgroundColor,
          };
        }""", key,
    )


def audit_classic_page(page, key):
    return page.evaluate(
        """(key) => {
          const vw = innerWidth;
          const visible = el => {
            if (!el) return false;
            const r = el.getBoundingClientRect(), s = getComputedStyle(el);
            return r.width > 1 && r.height > 1 && s.display !== 'none' && s.visibility !== 'hidden';
          };
          const navLinks = [...document.querySelectorAll('#nav a')];
          const active = (document.querySelector('#nav a.selected') || {}).getAttribute
            ? document.querySelector('#nav a.selected').getAttribute('href') : null;
          const pending = [];
          const switchButtons = [...document.querySelectorAll('#classicHeader .ui-switch button')];
          for (const button of switchButtons) {
            const r = button.getBoundingClientRect();
            if (!visible(button) || r.left < -0.5 || r.right > vw + 0.5) {
              pending.push(['switch', button.textContent.trim(), Math.round(r.left), Math.round(r.right)]);
            }
          }
          for (const el of document.querySelectorAll('main button, main select, main input, main textarea, main a')) {
            if (!visible(el)) continue;
            if (el.closest('.scroll') || el.closest('details:not([open])')) continue;
            const r = el.getBoundingClientRect();
            if (r.left < -0.5 || r.right > vw + 0.5) {
              pending.push([el.tagName, el.id || String(el.className).slice(0, 24), Math.round(r.left), Math.round(r.right)]);
            }
          }
          const sourceTitle = (document.querySelector('#title') || {}).textContent || '';
          const mirrorTitle = (document.querySelector('#classicTitle') || {}).textContent || '';
          return {
            ui: document.body.dataset.ui,
            page: document.body.dataset.page,
            title: sourceTitle,
            mirrorTitle,
            navCount: navLinks.length,
            active,
            switchVisible: switchButtons.length === 2 && switchButtons.every(visible),
            asideVisible: visible(document.querySelector('#classicAside')),
            headerVisible: visible(document.querySelector('#classicHeader')),
            waHeaderVisible: visible(document.querySelector('.wa-header')),
            badControls: pending.slice(0, 12),
            scrollWidth: document.documentElement.scrollWidth,
            bodyWidth: document.body.scrollWidth,
            innerWidth: vw,
            bodyBackground: getComputedStyle(document.body).backgroundColor,
            atlasClass: document.body.classList.contains('atlas-full'),
          };
        }""", key,
    )


def audit_viewport(browser, base_url, workspace, vw, vh, screenshots_dir, report):
    set_ui_preference(base_url, "atlas", "console")
    context = browser.new_context(viewport={"width": vw, "height": vh})
    page = context.new_page()
    recorder = Recorder(page)
    page.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
    wait_boot(page)
    page.wait_for_timeout(500)
    pages = {}
    for key in PAGE_ORDER:
        page.click(f'#nav a[href="#{key}"]')
        wait_page(page, key)
        info = audit_page(page, key)
        check(info["page"] == key, f"{vw}x{vh} {key}: wrong data-page {info['page']}")
        check(info["title"] == NAV_LABELS[key], f"{vw}x{vh} {key}: wrong title {info['title']}")
        check(info["navCount"] == 12, f"{vw}x{vh} {key}: expected 12 nav links")
        check(info["active"] == "#" + key, f"{vw}x{vh} {key}: active nav is {info['active']}")
        check(not info["navBad"], f"{vw}x{vh} {key}: clipped nav entries {info['navBad']}")
        check(not info["badControls"], f"{vw}x{vh} {key}: clipped controls {info['badControls']}")
        check(not info["light"], f"{vw}x{vh} {key}: light backgrounds remain {info['light']}")
        check(info["scrollWidth"] <= info["innerWidth"] and info["bodyWidth"] <= info["innerWidth"],
              f"{vw}x{vh} {key}: horizontal overflow {info['scrollWidth']}/{info['innerWidth']}")
        check(info["bodyBackground"] in ("rgb(0, 0, 0)", "rgba(0, 0, 0, 0)"),
              f"{vw}x{vh} {key}: body background is {info['bodyBackground']}")
        assert_masked(page, workspace)
        if key in ("dashboard", "forecast", "data", "settings") or (vw, vh) == (1366, 768):
            shot = screenshots_dir / f"webstyle-full-{key}-{vw}x{vh}.png"
            page.screenshot(path=str(shot), full_page=True)
            info["screenshot"] = str(shot.relative_to(ROOT)) if shot.is_relative_to(ROOT) else str(shot)
        pages[key] = info

    # Same DOM/state under the classic blue-white skin at this viewport/zoom.
    page.click('#waUiSwitch button[data-ui-choice="classic"]')
    page.wait_for_function(
        "() => document.body.dataset.ui==='classic' && !document.body.classList.contains('atlas-full') && "
        "!!document.querySelector('#classicAside').offsetWidth", timeout=10000,
    )
    page.wait_for_timeout(250)
    classic_pages = {}
    for key in PAGE_ORDER:
        page.click(f'#nav a[href="#{key}"]')
        wait_page(page, key)
        info = audit_classic_page(page, key)
        check(info["ui"] == "classic" and not info["atlasClass"],
              f"{vw}x{vh} classic {key}: wrong skin {info}")
        check(info["page"] == key, f"{vw}x{vh} classic {key}: wrong data-page {info['page']}")
        check(info["title"] == NAV_LABELS[key] and info["mirrorTitle"] == NAV_LABELS[key],
              f"{vw}x{vh} classic {key}: title/mirror mismatch {info['title']}/{info['mirrorTitle']}")
        check(info["navCount"] == 12, f"{vw}x{vh} classic {key}: expected 12 nav links")
        check(info["active"] == "#" + key, f"{vw}x{vh} classic {key}: active nav is {info['active']}")
        check(info["switchVisible"], f"{vw}x{vh} classic {key}: switch not visible")
        check(info["asideVisible"] and info["headerVisible"] and not info["waHeaderVisible"],
              f"{vw}x{vh} classic {key}: chrome visibility wrong")
        check(not info["badControls"], f"{vw}x{vh} classic {key}: clipped controls {info['badControls']}")
        check(info["scrollWidth"] <= info["innerWidth"] and info["bodyWidth"] <= info["innerWidth"],
              f"{vw}x{vh} classic {key}: horizontal overflow {info['scrollWidth']}/{info['innerWidth']}")
        check(info["bodyBackground"] not in ("rgb(0, 0, 0)", "rgba(0, 0, 0, 0)"),
              f"{vw}x{vh} classic {key}: classic body still black")
        assert_masked(page, workspace)
        if key in ("dashboard", "forecast", "models", "settings") and (vw, vh) == (1366, 768):
            shot = screenshots_dir / f"unified-classic-{key}-{vw}x{vh}.png"
            page.screenshot(path=str(shot), full_page=True)
            info["screenshot"] = str(shot.relative_to(ROOT)) if shot.is_relative_to(ROOT) else str(shot)
        classic_pages[key] = info
    page.click('#classicUiSwitch button[data-ui-choice="atlas"]')
    page.wait_for_function("() => document.body.dataset.ui==='atlas' && document.body.classList.contains('atlas-full')",
                           timeout=10000)
    recorder.assert_clean(f"{vw}x{vh} viewport audit")
    report["viewports"][f"{vw}x{vh}"] = {
        "viewport": [vw, vh],
        "pages": pages,
        "classic_pages": classic_pages,
        "console_errors": recorder.console,
        "failed_requests": recorder.failed,
        "http_errors": recorder.http_errors,
    }
    context.close()


def expect_download(page, selector, report, label, min_bytes=1):
    with page.expect_download(timeout=30000) as info:
        page.click(selector)
    download = info.value
    path = Path(download.path())
    size = path.stat().st_size
    check(size >= min_bytes, f"{label}: download too small ({size} bytes)")
    report["downloads"].append({"action": label, "filename": download.suggested_filename, "bytes": size})
    return download


def close_modal(page):
    if page.locator("#modal").evaluate("e => e.open"):
        page.locator("#modal form button").click()
        page.wait_for_timeout(150)



def expected_energy_mwh(series):
    if not isinstance(series, dict):
        return None
    step = series.get("step_hours")
    if step is None and series.get("step_minutes") is not None:
        step = float(series["step_minutes"]) / 60.0
    if step is None:
        return None
    values = [float(v) for v in (series.get("values_mw") or []) if v is not None]
    if not values:
        return None
    return sum(values) * float(step)


def parse_energy_text(text, label="电量"):
    match = re.search(re.escape(label) + r".*?(\d+(?:\.\d+)?|—)\s*MWh", text, re.S)
    if not match:
        return None
    return None if match.group(1) == "—" else float(match.group(1))


def install_champion_job_capture(page):
    page.add_init_script(
        """(() => {
          if (window.__championJobResults) return;
          window.__championJobResults = [];
          const original = window.fetch;
          window.fetch = async (...args) => {
            const response = await original(...args);
            try {
              const input = args[0], init = args[1];
              if (String(input).includes('/api/atlas') && init && typeof init.body === 'string'
                  && init.body.includes('champion_job')) {
                const data = await response.clone().json();
                if (data && data.state === 'done') window.__championJobResults.push(data);
              }
            } catch (e) {}
            return response;
          };
        })()"""
    )


def latest_done_job(page):
    return page.evaluate("() => (window.__championJobResults || []).slice(-1)[0] || null")


def install_constant_power_hook(page):
    page.add_init_script(
        """(() => {
          if (window.__constantPowerHook) return;
          window.__constantPowerHook = true;
          const original = window.fetch;
          window.fetch = async (...args) => {
            const response = await original(...args);
            try {
              const input = args[0], init = args[1];
              if (!String(input).includes('/api/atlas') || !init || typeof init.body !== 'string'
                  || !init.body.includes('champion_job') || !window.__constantPowerCurve) {
                return response;
              }
              const data = await response.json();
              const headers = new Headers(response.headers);
              headers.delete('content-length');
              if (data && data.state === 'done') {
                const fake = window.__constantPowerCurve;
                data.result = {...(data.result || {}), ...fake.result};
                data.comparison = {...(data.comparison || {}), ...(fake.comparison || {})};
              }
              return new Response(JSON.stringify(data), {
                status: response.status, statusText: response.statusText, headers,
              });
            } catch (e) {
              return response;
            }
          };
        })()"""
    )


def set_constant_power_curve(page, spec):
    page.evaluate(
        """(spec) => {
          const series = {
            labels: spec.labels, values_mw: spec.values_mw, unit: 'MW',
            aggregation: spec.aggregation || 'future_24_steps',
          };
          if (spec.step_hours !== undefined) series.step_hours = spec.step_hours;
          if (spec.step_minutes !== undefined) series.step_minutes = spec.step_minutes;
          window.__constantPowerCurve = {
            result: {
              mode: 'portable_db_free', issue_at: null, future_steps: null, live_steps: null,
              series,
              series_by_lead: spec.by_lead ? { '60': series } : {},
              leads: spec.by_lead ? [60] : [],
              default_lead: spec.by_lead ? 60 : null,
            },
            comparison: { max_abs_diff_kw: 0.0007, samples: spec.values_mw.length,
                          comparison_reference_label: '导出时验证最大差' },
          };
        }""", spec,
    )


def constant_power_suite(browser, base_url, workspace, report):
    """Constant-power energy math across both versions and restored cockpit view."""
    result = {}
    cases = (
        ("10min_constant", {
            "labels": ["00:00", "00:10", "00:20", "00:30"],
            "values_mw": [10, 10, 10, 10], "step_minutes": 10,
            "aggregation": "future_24_steps",
        }, "6.7"),
        ("1h_constant", {
            "labels": ["00:00", "01:00", "02:00", "03:00"],
            "values_mw": [10, 10, 10, 10], "step_hours": 1,
            "aggregation": "hourly_mean", "by_lead": True,
        }, "40.0"),
        ("missing_step", {
            "labels": ["00:00", "00:10", "00:20", "00:30"],
            "values_mw": [10, 10, 10, 10], "aggregation": "unknown_step",
        }, None),
    )
    for label in ("webstyle", "originalstyle"):
        set_ui_preference(base_url, "atlas", "console")
        context = browser.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
        page = context.new_page()
        recorder = Recorder(page)
        install_constant_power_hook(page)
        page.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
        wait_boot(page)
        if label == "originalstyle":
            page.click('#waUiSwitch button[data-ui-choice="classic"]')
            page.wait_for_function(
                "() => document.body.dataset.ui==='classic' && !document.body.classList.contains('atlas-full')",
                timeout=10000,
            )
            page.wait_for_timeout(250)
        page.click('#nav a[href="#forecast"]')
        wait_page(page, "forecast")
        page.wait_for_function("() => { const b=document.querySelector('#ciRun'); return b && !b.disabled; }",
                               timeout=15000)
        entries = {}
        for name, spec, expected in cases:
            set_constant_power_curve(page, spec)
            page.wait_for_function("() => { const b=document.querySelector('#ciRun'); return b && !b.disabled; }",
                                   timeout=10000)
            page.click("#ciRun")
            if expected is None:
                page.wait_for_function(
                    "() => { const h=document.querySelector('#championInline .ci-curve-head'); "
                    "return h && h.textContent.includes('电量 — MWh') && h.textContent.includes('4 点') "
                    "&& document.querySelector('#championInline .ci-curve svg'); }", timeout=30000,
                )
                head = page.locator("#championInline .ci-curve-head").inner_text()
                value = parse_energy_text(head)
                check(value is None and "电量 — MWh" in head, f"{label} {name}: missing step wrongly rendered: {head}")
                entries[name] = {"energy_mwh": None, "display": "— MWh"}
            else:
                page.wait_for_function(
                    "(exp) => { const h=document.querySelector('#championInline .ci-curve-head'); "
                    "return h && h.textContent.includes('电量 ' + exp + ' MWh') && "
                    "h.textContent.includes('4 点') && document.querySelector('#championInline .ci-curve svg'); }",
                    arg=expected, timeout=30000,
                )
                head = page.locator("#championInline .ci-curve-head").inner_text()
                value = parse_energy_text(head)
                check(value is not None and abs(value - float(expected)) < 0.051,
                      f"{label} {name}: constant power energy expected {expected}, got {head}")
                entries[name] = {"energy_mwh": value, "expected": float(expected)}
        assert_masked(page, workspace)
        recorder.assert_clean(f"{label} constant-power energy")
        result[label] = entries
        context.close()

    # Cockpit view uses the same explicit step contract in its stats row.
    set_ui_preference(base_url, "atlas", "console")
    context = browser.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
    page = context.new_page()
    recorder = Recorder(page)
    install_constant_power_hook(page)
    page.goto(base_url + "/atlas-cockpit.html", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => document.querySelector('#chart path') && document.querySelectorAll('#matrix .heat i').length>=24",
        timeout=30000,
    )
    page.click('#nav button[data-task="ultra_short"]')
    page.wait_for_function("() => document.querySelector('#title').textContent.includes('超短期')", timeout=15000)
    page.wait_for_timeout(200)
    page.click('#modeSwitch button[data-mode="run"]')
    page.wait_for_function("() => document.querySelector('#runInfer') && !document.querySelector('#runInfer').disabled",
                           timeout=15000)
    entries = {}
    for name, spec, expected in cases:
        set_constant_power_curve(page, spec)
        page.click("#runInfer")
        if expected is None:
            page.wait_for_function(
                "() => { const s=document.querySelector('#stats'); "
                "return s && s.textContent.includes('预计电量') && s.textContent.includes('—MWh'); }",
                timeout=30000,
            )
            page.wait_for_timeout(150)
            text = page.locator("#stats").inner_text()
            value = parse_energy_text(text, label="预计电量")
            check(value is None and "预计电量" in text and "—MWh" in text.replace("\n", ""),
                  f"cockpit {name}: missing step wrongly rendered: {text}")
            entries[name] = {"energy_mwh": None, "display": "— MWh"}
        else:
            page.wait_for_function(
                "(exp) => { const s=document.querySelector('#stats'); "
                "return s && s.textContent.includes('预计电量') && "
                "s.textContent.includes(exp) && s.textContent.includes('MWh'); }",
                arg=expected, timeout=30000,
            )
            page.wait_for_timeout(150)
            text = page.locator("#stats").inner_text()
            value = parse_energy_text(text, label="预计电量")
            check(value is not None and abs(value - float(expected)) < 0.051,
                  f"cockpit {name}: constant power energy expected {expected}, got {text}")
            entries[name] = {"energy_mwh": value, "expected": float(expected)}
    assert_masked(page, workspace)
    recorder.assert_clean("cockpit constant-power energy")
    result["cockpit"] = entries
    context.close()
    report["constant_power_energy"] = result

def functional_suite(browser, base_url, workspace, proc, work, report):
    set_ui_preference(base_url, "atlas", "console")
    context = browser.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
    page = context.new_page()
    recorder = Recorder(page)
    install_champion_job_capture(page)
    ops = report["operations"]

    page.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
    wait_boot(page)
    page.wait_for_timeout(600)
    assert_masked(page, workspace)
    check((page.locator("#waBadge").text_content() or "").startswith("本地服务"), "service badge not connected")

    # Help dialog
    page.click("#help")
    page.wait_for_selector("#modal[open]")
    help_text = page.locator("#body").inner_text()
    for token in ("使用说明", "综合驾驶舱", "快速预测", "冠军模型", "自动运行", "数据管理", "系统设置", "数据边界"):
        check(token in help_text, f"help dialog missing {token}")
    close_modal(page)
    ops["help"] = {"opened": True, "content_chars": len(help_text), "masked": True}

    # Dashboard: fleet card enters forecast, back returns to cluster
    check(page.locator("#fleet button").count() >= 10, "dashboard fleet cards missing")
    first_id = page.locator("#fleet button").first.get_attribute("data-id")
    page.locator("#fleet button").first.click()
    wait_page(page, "forecast")
    check(page.locator("#target").input_value() == first_id, "fleet card did not select turbine")
    page.click("#back")
    page.wait_for_timeout(150)
    check(page.locator("#target").input_value() == "cluster", "back did not reset cluster target")
    ops["fleet_click"] = {"turbine": first_id, "route": "forecast"}

    # Quick prediction and custom new run
    page.click('#nav a[href="#dashboard"]')
    wait_page(page, "dashboard")
    page.wait_for_function("() => !document.querySelector('#quickRun').disabled", timeout=10000)
    page.click("#quickRun")
    page.wait_for_function(
        "() => /已保存批次|已复用批次/.test(document.querySelector('#jobState').textContent||'')",
        timeout=60000,
    )
    page.wait_for_timeout(500)
    quick_tag = page.locator("#sourceTag").inner_text()
    check("本机预测" in quick_tag, f"quick run did not open saved batch: {quick_tag}")
    ops["quick_run"] = {"source": quick_tag, "job": page.locator("#jobState").inner_text()}

    page.click("#newRun")
    page.wait_for_selector("#modal[open]")
    page.select_option("#newTask", "day")
    page.fill("#newDate", "2024-12-12")
    page.click("#submitRun")
    page.wait_for_function("() => !document.querySelector('#modal').open", timeout=60000)
    page.wait_for_timeout(400)
    custom_tag = page.locator("#sourceTag").inner_text()
    check("本机预测" in custom_tag, f"custom run did not open saved batch: {custom_tag}")
    ops["new_run"] = {"source": custom_tag}

    # Built-in history replay, detail modal, CSV/Excel exports and trial batch
    page.select_option("#source", "old")
    page.wait_for_function("() => document.querySelector('#sourceTag').textContent==='历史回放'", timeout=15000)
    page.click('#nav a[href="#forecast"]')
    wait_page(page, "forecast")
    page.select_option("#target", "cluster")
    page.wait_for_timeout(200)
    page.select_option("#method", index=1)
    page.wait_for_timeout(200)
    page.click("#detail")
    page.wait_for_selector("#modal[open]")
    detail_rows = page.locator("#body tr").count()
    check(detail_rows > 10, "detail modal has no rows")
    close_modal(page)
    expect_download(page, "#export", report, "forecast CSV", min_bytes=1000)
    if page.locator("#compare").is_visible():
        page.check("#compare")
        page.wait_for_timeout(150)
        check("对照" in page.locator("#cmpLabel").inner_text() or page.locator("#cmp").inner_text(), "compare legend empty")
        page.uncheck("#compare")
    page.click("#da")
    page.wait_for_timeout(600)
    check(page.locator("#chart svg").count() > 0, "day-ahead tab did not render chart")
    page.click("#us")
    page.wait_for_timeout(300)
    page.click("#batch")
    page.wait_for_selector("#modal[open]")
    sample_download = expect_download(page, "#example", report, "trial batch sample JSON", min_bytes=100)
    sample_path = work / "ultra-input.json"
    sample_download.save_as(str(sample_path))
    page.set_input_files("#inputData", str(sample_path))
    page.wait_for_function("() => (document.querySelector('#output')?.textContent||'').includes('试算结果') && document.querySelector('#graph svg')", timeout=15000)
    batch_summary = page.locator("#summary").inner_text()
    check("MW" in batch_summary, "trial batch summary missing")
    expect_download(page, "#saveResult", report, "trial batch forecast CSV", min_bytes=100)
    close_modal(page)
    ops["forecast_replay"] = {"detail_rows": detail_rows, "trial_summary": batch_summary}

    # Batch analysis/comparison
    page.click('#nav a[href="#analysis"]')
    wait_page(page, "analysis")
    page.select_option("#scope", "ultra")
    page.wait_for_function("() => document.querySelectorAll('#pickList input').length>=2", timeout=15000)
    page.wait_for_function("() => document.querySelector('#overlayPlot svg') && document.querySelectorAll('#statsTable tbody tr').length>=1", timeout=20000)
    analysis_batches = page.locator("#pickList input").count()
    analysis_rows = page.locator("#statsTable tbody tr").count()
    expect_download(page, "#compareExcel", report, "batch comparison Excel", min_bytes=1000)
    page.fill("#begin", "2024-10-01")
    page.fill("#end", "2024-10-02")
    page.dispatch_event("#end", "change")
    page.wait_for_timeout(300)
    page.click("#resetDates")
    page.wait_for_timeout(300)
    ops["analysis"] = {"batches": analysis_batches, "stats_rows": analysis_rows}

    # Auto run start/pause
    page.click('#nav a[href="#auto"]')
    wait_page(page, "auto")
    check(page.locator("#auStart").is_enabled(), "auto start should be enabled while paused")
    page.click("#auStart")
    page.wait_for_function("() => !document.querySelector('#auPause').disabled", timeout=10000)
    page.click("#auPause")
    page.wait_for_function("() => !document.querySelector('#auStart').disabled", timeout=10000)
    ops["auto_run"] = {
        "state_after_pause": page.locator("#auStart").inner_text(),
        "cards": page.locator("#jobCards > div").count(),
        "log_rows": page.locator("#auLog > div").count(),
    }

    # Guangxi assessment
    page.click('#nav a[href="#gx"]')
    wait_page(page, "gx")
    page.click("#gx details summary")
    page.fill("#gxMarks", "08:15,32.5")
    page.wait_for_timeout(100)
    check("修正待重新计算" in page.locator("#gxMsg").inner_text(), "gx input did not invalidate result")
    page.click("#gxGo")
    page.wait_for_function("() => /按本机已保存预测复盘/.test(document.querySelector('#gxMsg').textContent||'')", timeout=15000)
    first_date = page.locator("#gxBody [data-gx]").first.inner_text()
    page.locator("#gxBody [data-gx]").first.click()
    page.wait_for_timeout(500)
    check(page.locator("#gxDate").input_value() == first_date, "gx month record click did not change date")
    ops["gx"] = {"date": first_date, "tables": page.locator("#gxBody table").count()}

    # Dual-target validation
    page.click('#nav a[href="#stage15"]')
    wait_page(page, "stage15")
    page.select_option("#period15", "scenario")
    page.select_option("#task15", "day")
    page.select_option("#ref15", "1")
    page.fill("#tariff15", "350")
    page.wait_for_timeout(300)
    expect_download(page, "#csv15", report, "dual-target daily CSV", min_bytes=100)
    ops["stage15"] = {"tables": page.locator("#result15 table").count(), "bars": page.locator("#result15 svg rect").count()}

    # Monthly validation
    page.click('#nav a[href="#month14"]')
    wait_page(page, "month14")
    page.select_option("#mTask", "day")
    page.wait_for_timeout(300)
    page.select_option("#mScope", "1")
    page.wait_for_timeout(300)
    page.locator("#mResult [data-md]").first.click()
    page.wait_for_selector("#modal[open]")
    month_rows = page.locator("#body tr").count()
    check(month_rows > 10, "monthly day detail modal has no rows")
    close_modal(page)
    expect_download(page, "#mExport", report, "monthly daily CSV", min_bytes=100)
    ops["month14"] = {"detail_rows": month_rows}

    # Model evaluation
    page.click('#nav a[href="#lab"]')
    wait_page(page, "lab")
    page.select_option("#trialTask", "ultra")
    page.select_option("#trialScope", "valid")
    page.select_option("#trialCandidate", "2")
    page.fill("#trialPrice", "300")
    page.wait_for_timeout(300)
    expect_download(page, "#trialExport", report, "evaluation daily CSV", min_bytes=100)
    ops["lab"] = {"tables": page.locator("#trialBody table").count()}

    # Turbine archive search/filter (both masked alias and raw id)
    page.click('#nav a[href="#units"]')
    wait_page(page, "units")
    page.fill("#query", "机组0")
    page.wait_for_timeout(200)
    alias_rows = page.locator("#unitList tbody tr").count()
    check(alias_rows == 9, f"masked unit search expected 9 rows, got {alias_rows}")
    page.fill("#query", "机组08")
    page.wait_for_timeout(200)
    check(page.locator("#unitList tbody tr").count() == 1, "single masked unit search failed")
    page.fill("#query", "F01")
    page.wait_for_timeout(200)
    check(page.locator("#unitList tbody tr").count() == 1, "raw unit id search failed")
    page.fill("#query", "")
    page.select_option("#rating", "5.27")
    page.wait_for_timeout(200)
    rating_rows = page.locator("#unitList tbody tr").count()
    check(rating_rows == 8, f"rating filter expected 8 rows, got {rating_rows}")
    page.select_option("#rating", "")
    page.wait_for_timeout(200)
    unit_button = page.locator("#unitList [data-unit]").first
    unit_id = unit_button.get_attribute("data-unit")
    unit_button.click()
    wait_page(page, "forecast")
    page.wait_for_function("(id) => document.querySelector('#target').value===id", arg=unit_id, timeout=5000)
    ops["units"] = {"alias_rows": alias_rows, "rating_rows": rating_rows, "selected": unit_id}

    # Data management: catalogue, filters, real CSV import, feature build, browser trial and save
    page.click('#nav a[href="#data"]')
    wait_page(page, "data")
    expect_download(page, "#catalog", report, "data catalog CSV", min_bytes=100)
    page.select_option("#month", "2024-10")
    page.wait_for_timeout(150)
    oct_rows = page.locator("#records tbody tr").count()
    page.check("#missing")
    page.wait_for_timeout(150)
    missing_rows = page.locator("#records tbody tr").count()
    check(0 < missing_rows < oct_rows, "catalogue incomplete filter failed")
    page.uncheck("#missing")

    # It intentionally uses a disposable synthetic import file in the temp workspace.
    scada_path = work / "F01-20250101.csv"
    gfs_path = work / "GFS-20250101.csv"
    scada_path.write_text(
        "\ufeff统计时间,设备名称,型号名称,平均网侧有功功率(kW),平均风速(m/s),平均叶轮转速瞬时值(rpm),"
        "平均发电机转速瞬时值(rpm),平均1#变桨桨距角(deg),平均2#变桨桨距角(deg),平均3#变桨桨距角(deg),"
        "风机正常运行时间(h),风机故障时间(h),风机维护时间(h)\n"
        "2025-01-01 00:00,F01,GW191/5270,1000,8,10,1200,5,5,5,1,0,0\n",
        encoding="utf-8",
    )
    gfs_path.write_text(
        "\ufeffissue_time_bj,valid_time_bj,lead_hour,u100,v100,t2m,sp,rh\n"
        "2025-01-01 00:00,2025-01-01 01:00,1,5,-2,280,101000,60\n",
        encoding="utf-8",
    )
    inv_before = page.locator("#inventory").inner_text()
    page.set_input_files("#raw", [str(scada_path), str(gfs_path)])
    page.wait_for_function("() => !document.querySelector('#load').disabled", timeout=5000)
    page.click("#load")
    page.wait_for_function("() => /已处理 2 个文件，失败 0 个/.test(document.querySelector('#progress').textContent||'')", timeout=30000)
    check(page.locator("#reports tbody tr").count() == 2, "import report rows mismatch")
    expect_download(page, "#quality", report, "import quality report CSV", min_bytes=100)
    page.click("#refresh")
    page.wait_for_function("() => (document.querySelector('#inventory').textContent||'').includes('本机数据\u300013 个文件')", timeout=10000)
    inv_after = page.locator("#inventory").inner_text()

    page.click("#sampleTime")
    page.select_option("#kind", "day")
    page.fill("#when", "2024-10-01")
    page.click("#build")
    page.wait_for_selector("#getInput", timeout=30000)
    expect_download(page, "#getInput", report, "day feature input JSON", min_bytes=100)
    page.click("#tryRaw")
    page.wait_for_function("() => document.querySelector('#modal').open && document.querySelector('#rawGraph svg')", timeout=15000)
    trial_text = page.locator("#rawGraph").inner_text()
    check("MW" in trial_text or page.locator("#rawGraph svg").count() > 0, "data browser trial did not render")
    close_modal(page)

    page.select_option("#kind", "ultra")
    page.fill("#when", "2024-10-01")
    page.fill("#at", "06:00")
    page.click("#build")
    page.wait_for_selector("#saveForecast", timeout=30000)
    page.click("#saveForecast")
    page.wait_for_selector("#modal[open]")
    check(page.locator("#newTask").input_value() == "ultra", "save forecast modal task mismatch")
    page.click("#submitRun")
    page.wait_for_function("() => !document.querySelector('#modal').open", timeout=60000)
    page.wait_for_function("() => (document.querySelector('#sourceTag').textContent||'').includes('本机预测')", timeout=15000)
    ops["data"] = {
        "catalog_oct_rows": oct_rows, "missing_rows": missing_rows,
        "inventory_before": inv_before, "inventory_after": inv_after,
        "feature_saved_source": page.locator("#sourceTag").inner_text(),
    }

    # Model management: legacy package export/compare/apply and engine registry
    page.click('#nav a[href="#models"]')
    wait_page(page, "models")
    page.locator('#modelList [data-pack="false"]').click()
    page.wait_for_function("() => document.querySelector('#modal').open && document.querySelector('#save')", timeout=30000)
    model_download = expect_download(page, "#save", report, "day model JSON", min_bytes=1000)
    model_path = work / "ET-1.json"
    model_download.save_as(str(model_path))
    model_obj = json.loads(model_path.read_text(encoding="utf-8"))
    check(model_obj.get("schema") == "wind-day-ET-1", "unexpected model package schema")
    model_obj["version"] = "test-02"
    test_model = work / "ET-1-test-02.json"
    test_model.write_text(json.dumps(model_obj), encoding="utf-8")
    page.set_input_files("#file", str(test_model))
    page.wait_for_function("() => /候选 test-02/.test(document.querySelector('#status').textContent||'')", timeout=20000)
    check(page.locator("#apply").is_enabled(), "model candidate apply should be enabled")
    page.click("#apply")
    page.wait_for_function("() => !document.querySelector('#modal').open", timeout=10000)
    page.wait_for_function("() => (document.querySelector('#modelList').textContent||'').includes('test-02')", timeout=10000)
    page.click("#models")
    page.wait_for_selector("#registry:not([hidden])")
    registry_rows = page.locator("#registry tbody tr").count()
    check(registry_rows >= 6, f"model registry rows expected >=6, got {registry_rows}")
    close_modal(page)
    ops["models"] = {"legacy_package_applied": "test-02", "registry_rows": registry_rows}

    # Champion portable inference: V7 fixed, V7 simulated live, V38, V33
    page.click('#nav a[href="#forecast"]')
    wait_page(page, "forecast")
    page.wait_for_function("() => document.querySelectorAll('#ciTasks button').length===3", timeout=15000)
    champ = {}
    infer_requests = []
    page.on("request", lambda request: infer_requests.append(request.post_data or "")
            if "/api/atlas" in request.url and '"champion_infer"' in (request.post_data or "") else None)

    def run_champ(expected_points, label):
        page.wait_for_function("() => { const b=document.querySelector('#ciRun'); return b && !b.disabled; }", timeout=15000)
        page.click("#ciRun")
        page.wait_for_function(
            "(pts) => { const p=document.querySelector('#championInline'); "
            "return p && p.textContent.includes('可携带模型推理完成') && "
            "p.textContent.includes('任务 done') && p.textContent.includes(pts) && p.querySelector('.ci-curve svg'); }",
            arg=expected_points, timeout=60000,
        )
        tag = page.locator("#championInline .ci-actions .ci-tag.ok").inner_text()
        check("导出时验证最大差" in tag, f"{label}: tag missing export-reference label: {tag}")
        match = re.search(r"导出时验证最大差\s+([\d.]+)\s*kW", tag)
        check(match is not None, f"{label}: missing reference diff in {tag}")
        value = float(match.group(1))
        check(value < 0.1, f"{label}: diff too large {value}")
        job = latest_done_job(page)
        check(job and job.get("result"), f"{label}: champion_job result was not captured")
        result = job["result"]
        series = result.get("series") or {}
        expected_energy = expected_energy_mwh(series)
        check(expected_energy is not None, f"{label}: backend series missing explicit step metadata: {series}")
        head = page.locator("#championInline .ci-curve-head").inner_text()
        ui_energy = parse_energy_text(head)
        check(ui_energy is not None and abs(ui_energy - expected_energy) < 0.051,
              f"{label}: curve energy {ui_energy} != backend step energy {expected_energy:.2f} ({head})")
        champ[label] = {
            "max_abs_diff_kw": value, "job": page.locator("#championInline .ci-job").last.inner_text(),
            "tag": tag, "energy_mwh": ui_energy, "expected_energy_mwh": round(expected_energy, 4),
            "step_minutes": series.get("step_minutes"), "step_hours": series.get("step_hours"),
            "lead_unit": series.get("lead_unit"), "lead_days": series.get("lead_days"),
            "lead_minutes": series.get("lead_minutes"),
        }
        return tag, result

    _, v7_result = run_champ("34560 点", "V7_fixed")
    v7_series = v7_result["series"]
    check(v7_series.get("step_minutes") == 10 and abs(v7_series.get("step_hours") - 1 / 6) < 1e-9,
          f"V7 fixed backend step must be 10 min / 1/6 h: {v7_series.get('step_minutes')}/{v7_series.get('step_hours')}")
    check(v7_series.get("lead_unit") == "minute" and v7_series.get("lead_minutes") == 60, "V7 lead unit wrong")
    check(abs(champ["V7_fixed"]["energy_mwh"] - 305.5) <= 0.1,
          f"V7 fixed default energy expected 305.5 MWh, got {champ['V7_fixed']['energy_mwh']}")
    check(page.locator("#ciLead option").count() == 24, "V7 fixed should expose all 24 output leads")
    check(page.locator("#ciLead").input_value() == "60", "V7 fixed default lead should remain 60 min")
    points_before = page.locator("#championInline .ci-curve polyline").get_attribute("points")
    calls_before = len(infer_requests)
    page.select_option("#ciLead", "70")
    page.wait_for_timeout(180)
    points_after = page.locator("#championInline .ci-curve polyline").get_attribute("points")
    check(points_before and points_after and points_before != points_after, "V7 fixed lead switch did not update curve")
    check(len(infer_requests) == calls_before, "V7 fixed lead switch reran inference instead of reusing job result")
    check(page.locator("#championInline .ci-actions .ci-tag.ok").inner_text() == champ["V7_fixed"]["tag"],
          "V7 fixed lead switch changed the reference diff tag")
    v7_lead70_head = page.locator("#championInline .ci-curve-head").inner_text()
    v7_lead70_expected = expected_energy_mwh(v7_result["series_by_lead"]["70"])
    v7_lead70_energy = parse_energy_text(v7_lead70_head)
    check(v7_lead70_energy is not None and abs(v7_lead70_energy - v7_lead70_expected) < 0.051,
          f"V7 fixed 70min energy mismatch: {v7_lead70_energy} vs {v7_lead70_expected} ({v7_lead70_head})")
    check("144 点" in v7_lead70_head, "V7 fixed curve point count missing")
    champ["V7_fixed"]["lead_selection"] = {
        "options": 24, "default": "60", "switched": "70", "curve_changed": True, "reused_result": True,
        "energy_mwh_70": v7_lead70_energy,
    }

    page.click("#ciLiveMode")
    page.wait_for_timeout(200)
    check("模拟实时起报 10-21 12:00" in page.locator("#championInline").inner_text(), "live issue chip missing")
    _, v7_live_result = run_champ("240 点", "V7_simulated_live")
    v7_live_series = v7_live_result["series"]
    check(v7_live_series.get("step_minutes") == 10
          and abs(v7_live_series.get("step_hours") - 1 / 6) < 1e-9,
          f"V7 live backend step must be 10 min / 1/6 h: {v7_live_series}")
    check(abs(champ["V7_simulated_live"]["energy_mwh"] - 56.3) <= 0.1,
          f"V7 live energy expected 56.3 MWh, got {champ['V7_simulated_live']['energy_mwh']}")
    check(page.locator("#ciLead").count() == 0, "simulated live issue should not split its single-issue curve by lead")
    live_curve = page.locator("#championInline .ci-curve").inner_text()
    check("保留 24 步" in live_curve and "24 点" in live_curve, f"live curve lost 24 steps: {live_curve}")
    champ["V7_simulated_live"]["live_24_steps"] = True

    page.locator('#ciTasks button[data-task="day_ahead"]').click()
    page.wait_for_timeout(250)
    _, v38_result = run_champ("1440 点", "V38_day_ahead")
    v38_series = v38_result["series"]
    check(v38_series.get("step_minutes") == 60 and v38_series.get("step_hours") == 1.0,
          f"V38 backend step must be hourly 1 h: {v38_series.get('step_minutes')}/{v38_series.get('step_hours')}")
    check(v38_series.get("lead_unit") == "day" and v38_series.get("lead_days") == 0
          and "lead_minutes" not in v38_series, f"V38 lead metadata mislabeled: {v38_series}")
    check(abs(champ["V38_day_ahead"]["energy_mwh"] - 68.3) <= 0.1,
          f"V38 energy expected 68.3 MWh, got {champ['V38_day_ahead']['energy_mwh']}")
    check("提前日 D+0" in page.locator("#championInline .ci-curve-head").inner_text(),
          "day-ahead lead unit label should be day D+0, not minutes")
    check(page.locator("#ciLead").count() == 0, "day-ahead has only lead 0 and should not show a lead dropdown")

    page.locator('#ciTasks button[data-task="medium_term"]').click()
    page.wait_for_timeout(250)
    _, v33_result = run_champ("10080 点", "V33_medium_term")
    v33_series = v33_result["series"]
    check(v33_series.get("step_minutes") == 60 and v33_series.get("step_hours") == 1.0,
          f"V33 backend step must be hourly 1 h: {v33_series.get('step_minutes')}/{v33_series.get('step_hours')}")
    check(v33_series.get("lead_unit") == "day" and v33_series.get("lead_days") == 4
          and "lead_minutes" not in v33_series, f"V33 lead metadata mislabeled: {v33_series}")
    check(abs(champ["V33_medium_term"]["energy_mwh"] - 67.5) <= 0.1,
          f"V33 D+4 energy expected 67.5 MWh, got {champ['V33_medium_term']['energy_mwh']}")
    check(page.locator("#ciLead option").count() == 7, "V33 should expose D+1 through D+7 leads")
    check(page.locator("#ciLead").input_value() == "4", "V33 default lead should remain D+4")
    medium_before = page.locator("#championInline .ci-curve polyline").get_attribute("points")
    calls_before = len(infer_requests)
    page.select_option("#ciLead", "1")
    page.wait_for_timeout(180)
    medium_after = page.locator("#championInline .ci-curve polyline").get_attribute("points")
    check(medium_before and medium_after and medium_before != medium_after, "V33 lead switch did not update D1 curve")
    check(len(infer_requests) == calls_before, "V33 lead switch reran inference instead of reusing job result")
    check(page.locator("#championInline .ci-actions .ci-tag.ok").inner_text() == champ["V33_medium_term"]["tag"],
          "V33 lead switch changed the reference diff tag")
    v33_d1_head = page.locator("#championInline .ci-curve-head").inner_text()
    v33_d1_expected = expected_energy_mwh(v33_result["series_by_lead"]["1"])
    v33_d1_energy = parse_energy_text(v33_d1_head)
    check(v33_d1_energy is not None and abs(v33_d1_energy - v33_d1_expected) < 0.051,
          f"V33 D+1 energy mismatch: {v33_d1_energy} vs {v33_d1_expected} ({v33_d1_head})")
    check("24 点" in v33_d1_head, "V33 hourly curve point count missing")
    champ["V33_medium_term"]["lead_selection"] = {
        "options": 7, "default": "4", "switched": "1", "curve_changed": True, "reused_result": True,
        "energy_mwh_d1": v33_d1_energy,
    }
    check(page.evaluate("() => document.documentElement.scrollWidth <= innerWidth"),
          "champion curve caused horizontal overflow")
    panel_text = page.locator("#championInline").inner_text()
    for token in ("验证目标日", "固定验证切片", "当前实时采集 D+1", "未接入实时特征切片", "历史验证代理不代表本次正确概率",
                  "导出时验证最大差"):
        check(token in panel_text, f"champion panel missing boundary text: {token}")
    ops["champion"] = champ

    # Settings: preferences, backup, restore and shutdown
    page.click('#nav a[href="#settings"]')
    wait_page(page, "settings")
    page.select_option("#theme", "dark")
    page.select_option("#task", "day")
    page.check("#overlay")
    page.click("#commit")
    page.wait_for_function("() => (document.querySelector('#saved').textContent||'').includes('已保存')", timeout=10000)
    check(page.evaluate("getComputedStyle(document.body).backgroundColor") == "rgb(0, 0, 0)",
          "settings theme broke dark avionics palette")
    before_snapshots = page.locator('#snapshots option:not([value=""])').count()
    if before_snapshots == 0:
        check(page.locator("#restore").is_disabled(), "restore button should be disabled when no backups exist")
        check("暂无备份" in page.locator("#snapshots").inner_text(), "empty backups placeholder missing")
    page.click("#backup")
    page.wait_for_function("() => (document.querySelector('#safetyStatus').textContent||'').includes('备份已完成')", timeout=30000)
    page.wait_for_function(
        "(n) => document.querySelectorAll('#snapshots option:not([value=\"\"])').length>n",
        arg=before_snapshots, timeout=30000,
    )
    after_snapshots = page.locator('#snapshots option:not([value=""])').count()
    page.select_option("#snapshots", index=0)
    page.once("dialog", lambda dialog: dialog.accept())
    with page.expect_navigation(wait_until="domcontentloaded", timeout=30000):
        page.click("#restore")
    wait_boot(page)
    page.wait_for_timeout(400)
    assert_masked(page, workspace)
    check(page.locator("#nav a").count() == 12, "navigation missing after restore reload")
    ops["settings"] = {
        "prefs_saved": True, "backup_snapshots": [before_snapshots, after_snapshots],
        "restore_reloaded": True,
    }

    page.click('#nav a[href="#settings"]')
    wait_page(page, "settings")
    page.once("dialog", lambda dialog: dialog.accept())
    page.click("#shutdown")
    page.wait_for_function("() => document.body.textContent.includes('本机服务已停止')", timeout=15000)
    exit_code = proc.wait(timeout=15)
    ops["shutdown"] = {"exit_code": exit_code, "message": page.locator("body").inner_text()[:80]}

    recorder.assert_clean("functional suite")
    report["console_errors"] = recorder.console
    report["failed_requests"] = recorder.failed
    report["http_errors"] = recorder.http_errors
    context.close()



def install_fetch_wrapper(page):
    page.evaluate(
        """() => {
          if (window.__origFetch) return;
          window.__origFetch = window.fetch;
          window.__delayRules = [];
          window.__championDone = 0;
          window.fetch = async (input, init) => {
            const url = typeof input === 'string' ? input : input.url;
            let body = null;
            try { body = init && typeof init.body === 'string' ? JSON.parse(init.body) : null; } catch (e) {}
            for (const rule of (window.__delayRules || [])) {
              const matchesPath = url.includes(rule.path || '');
              const matchesId = rule.bodyId === undefined || (body && body.id === rule.bodyId);
              const matchesAction = rule.action === undefined || (body && body.action === rule.action);
              if (matchesPath && matchesId && matchesAction) {
                if (rule.delay) await new Promise(resolve => setTimeout(resolve, rule.delay));
                if (rule.fail) throw new TypeError('simulated network error');
              }
            }
            if (body && body.action === 'champion_infer') {
              window.__inferCalls = (window.__inferCalls || 0) + 1;
            }
            let response = await window.__origFetch(input, init);
            const matchedRules = (window.__delayRules || []).filter(rule => {
              const matchesPath = url.includes(rule.path || '');
              const matchesId = rule.bodyId === undefined || (body && body.id === rule.bodyId);
              const matchesAction = rule.action === undefined || (body && body.action === rule.action);
              return matchesPath && matchesId && matchesAction;
            });
            if (matchedRules.some(rule => rule.dropMaxDiff) && response.ok) {
              const data = await response.json();
              if (data && data.comparison && 'max_abs_diff_kw' in data.comparison) delete data.comparison.max_abs_diff_kw;
              if (data && data.result && data.result.comparison && 'max_abs_diff_kw' in data.result.comparison) {
                delete data.result.comparison.max_abs_diff_kw;
              }
              const headers = new Headers(response.headers);
              headers.delete('content-length');
              response = new Response(JSON.stringify(data), {
                status: response.status, statusText: response.statusText, headers,
              });
            }
            if (url.includes('/api/atlas') && body && body.action === 'champion_job') {
              response.clone().json().then(data => {
                if (data && (data.state === 'done' || data.state === 'error')) {
                  window.__championDone = (window.__championDone || 0) + 1;
                }
              }).catch(() => {});
            }
            return response;
          };
        }"""
    )


def set_fetch_rules(page, rules):
    page.evaluate("rules => { window.__delayRules = rules; }", rules)


def race_suite(browser, base_url, workspace, report):
    """Real browser JS behavior for delayed replay/records, task switching and dirty masking."""
    set_ui_preference(base_url, "atlas", "console")
    context = browser.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
    page = context.new_page()
    recorder = Recorder(page, ignore_aborted=True)
    page.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
    wait_boot(page)
    page.wait_for_timeout(500)
    page.wait_for_function("() => document.querySelectorAll('#recordsPick option').length>=2", timeout=10000)
    assert_masked(page, workspace)
    result = {}

    # 1) Delayed record responses: older 90 ms request must not overwrite newer 5 ms selection.
    registry = http_json(base_url + "/api/registry")
    day_ids = [row["id"] for row in registry["history"] if row["task"] == "day"]
    ultra_ids = [row["id"] for row in registry["history"] if row["task"] == "ultra"]
    check(day_ids and ultra_ids, "record race needs day and ultra history")
    older, newer = day_ids[0], ultra_ids[0]
    install_fetch_wrapper(page)
    set_fetch_rules(page, [
        {"path": "/api/result", "bodyId": older, "delay": 90},
        {"path": "/api/result", "bodyId": newer, "delay": 5},
    ])
    page.evaluate(
        """([a, b]) => {
          const pick = document.getElementById('recordsPick');
          pick.value = String(a); pick.dispatchEvent(new Event('change'));
          pick.value = String(b); pick.dispatchEvent(new Event('change'));
        }""", [older, newer],
    )
    page.wait_for_timeout(250)
    tag = page.locator("#sourceTag").inner_text()
    check(page.locator("#recordsPick").input_value() == str(newer),
          f"record_race: stale record selection won ({page.locator('#recordsPick').input_value()} != {newer})")
    check(f"#{newer}" in tag, f"record_race: tag shows stale batch {tag}")
    check("on" in (page.locator("#us").get_attribute("class") or ""), "record_race: task tab did not follow newer record")
    result["record_race"] = {"older": older, "newer": newer, "final_tag": tag, "stale_selection_ignored": True}

    # Stale request failure must not surface an error over the newer successful record.
    set_fetch_rules(page, [
        {"path": "/api/result", "bodyId": older, "delay": 90, "fail": True},
        {"path": "/api/result", "bodyId": newer, "delay": 5},
    ])
    page.evaluate(
        """([a, b]) => {
          const pick = document.getElementById('recordsPick');
          window.__lastRecordError = '';
          pick.value = String(a); pick.dispatchEvent(new Event('change'));
          pick.value = String(b); pick.dispatchEvent(new Event('change'));
        }""", [older, newer],
    )
    page.wait_for_timeout(250)
    alert_text = page.locator("#alert").inner_text()
    check(page.locator("#recordsPick").input_value() == str(newer), "record_race: stale error changed selection")
    check(not alert_text, f"record_race: stale request error leaked: {alert_text}")
    result["record_race"]["stale_error_ignored"] = True

    # 2) Mode switch race: a slower day-mode load must not override a newer ultra switch.
    mode_state = page.evaluate(
        """async () => {
          await ensureDayAssets();
          const originalUltra = ensureUltraInputs, originalDay = ensureDayAssets;
          window.ensureUltraInputs = () => new Promise(resolve => setTimeout(resolve, 15));
          window.ensureDayAssets = () => new Promise(resolve => setTimeout(resolve, 80));
          const slowDay = mode(false);
          const fastUltra = mode(true);
          await Promise.all([slowDay, fastUltra]);
          window.ensureUltraInputs = originalUltra;
          window.ensureDayAssets = originalDay;
          return {
            ultraOn: document.getElementById('us').className,
            dayOn: document.getElementById('da').className,
            label: document.getElementById('dateLabel').textContent,
            hourHidden: document.getElementById('hour').hidden,
          };
        }"""
    )
    check("on" in mode_state["ultraOn"] and "on" not in mode_state["dayOn"],
          f"mode_race: slower day mode overrode ultra: {mode_state}")
    check(mode_state["label"] == "起报日期" and mode_state["hourHidden"] is False,
          f"mode_race: final controls not ultra: {mode_state}")
    result["mode_race"] = mode_state

    def fresh_forecast():
        page.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
        wait_boot(page)
        page.wait_for_timeout(400)
        page.click('#nav a[href="#forecast"]')
        wait_page(page, "forecast")
        page.wait_for_function("() => document.querySelectorAll('#ciTasks button').length===3", timeout=15000)
        install_fetch_wrapper(page)
        set_fetch_rules(page, [{"path": "/api/atlas", "action": "champion_job", "delay": 80}])

    def wait_submission_processed():
        page.wait_for_function("() => (window.__championDone || 0) >= 1", timeout=30000)
        page.wait_for_timeout(220)

    # 3) V7 submission switched to day_ahead must stay in the ultra_short context.
    fresh_forecast()
    page.wait_for_function("() => !document.querySelector('#ciRun').disabled", timeout=10000)
    page.click("#ciRun")
    page.locator('#ciTasks button[data-task="day_ahead"]').click()
    wait_submission_processed()
    check("日前" in page.locator("#ciTasks button.on").inner_text(), "champion_cross_task: not on day_ahead")
    day_ok = page.locator("#championInline .ci-actions .ci-tag.ok").count()
    day_job = page.locator("#championInline .ci-job").all_text_contents()
    day_error = page.locator("#championInline .ci-error").all_text_contents()
    check(day_ok == 0, "champion_cross_task: ultra result leaked into day_ahead panel")
    check(not any("34560" in text for text in day_job), f"champion_cross_task: ultra job leaked: {day_job}")
    check(not day_error, f"champion_cross_task: unexpected error: {day_error}")
    page.locator('#ciTasks button[data-task="ultra_short"]').click()
    page.wait_for_function(
        "() => { const panel=document.querySelector('#championInline'); "
        "const tag=panel.querySelector('.ci-actions .ci-tag.ok'); "
        "return tag && tag.textContent.includes('导出时验证最大差') && panel.textContent.includes('34560 点'); }",
        timeout=15000,
    )
    result["champion_cross_task"] = {
        "day_panel_clean": True,
        "restored_points": "34560",
        "restored_tag": page.locator("#championInline .ci-actions .ci-tag.ok").inner_text(),
    }

    # 4) Live-issue submission switched to fixed validation day must not share the result.
    fresh_forecast()
    page.wait_for_function("() => !document.querySelector('#ciRun').disabled", timeout=10000)
    page.click("#ciLiveMode")
    page.wait_for_timeout(100)
    page.click("#ciRun")
    page.locator("#ciFixedMode").click()
    wait_submission_processed()
    fixed_ok = page.locator("#championInline .ci-actions .ci-tag.ok").count()
    check(fixed_ok == 0, "champion_cross_date: live result leaked into fixed validation context")
    page.locator("#ciLiveMode").click()
    page.wait_for_function(
        "() => { const panel=document.querySelector('#championInline'); "
        "const tag=panel.querySelector('.ci-actions .ci-tag.ok'); "
        "return tag && tag.textContent.includes('模拟起报') && panel.textContent.includes('240 点'); }",
        timeout=15000,
    )
    result["champion_cross_date"] = {
        "fixed_panel_clean": True,
        "restored_points": "240",
        "restored_tag": page.locator("#championInline .ci-actions .ci-tag.ok").inner_text(),
    }

    # 5) Day-ahead champion submission switched to baseline model must not show under baseline.
    fresh_forecast()
    page.locator('#ciTasks button[data-task="day_ahead"]').click()
    page.wait_for_timeout(200)
    page.wait_for_function("() => !document.querySelector('#ciRun').disabled", timeout=10000)
    page.click("#ciRun")
    page.locator("#ciModels button").nth(1).click()
    wait_submission_processed()
    baseline_ok = page.locator("#championInline .ci-actions .ci-tag.ok").count()
    check(baseline_ok == 0, "champion_cross_model: champion result leaked into baseline model context")
    page.locator("#ciModels button").nth(0).click()
    page.wait_for_function(
        "() => { const panel=document.querySelector('#championInline'); "
        "const tag=panel.querySelector('.ci-actions .ci-tag.ok'); "
        "return tag && tag.textContent.includes('导出时验证最大差') && panel.textContent.includes('1440 点'); }",
        timeout=15000,
    )
    result["champion_cross_model"] = {
        "baseline_panel_clean": True,
        "restored_points": "1440",
        "restored_tag": page.locator("#championInline .ci-actions .ci-tag.ok").inner_text(),
    }

    # 5b) Missing exported reference value must display an em dash, never numeric zero.
    fresh_forecast()
    set_fetch_rules(page, [{"path": "/api/atlas", "action": "champion_job", "dropMaxDiff": True}])
    page.wait_for_function("() => !document.querySelector('#ciRun').disabled", timeout=10000)
    page.click("#ciRun")
    page.wait_for_function(
        "() => { const tag=document.querySelector('#championInline .ci-actions .ci-tag.ok'); "
        "return tag && tag.textContent.includes('导出时验证最大差 —'); }",
        timeout=30000,
    )
    missing_tag = page.locator("#championInline .ci-actions .ci-tag.ok").inner_text()
    check("导出时验证最大差 —" in missing_tag, f"missing reference diff label wrong: {missing_tag}")
    check(not re.search(r"导出时验证最大差\s+0(?:\.0+)?\s*kW", missing_tag),
          f"missing reference diff rendered as zero: {missing_tag}")
    result["missing_diff"] = {"tag": missing_tag, "rendered_as_zero": False}

    # 6) Clock ticks and dynamic renders must not trigger full-body mask rescans.
    page.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
    page.add_init_script(
        """() => {
          window.__maskWalk = { walks: 0, nodes: 0, maxNodes: 0 };
          const original = Document.prototype.createTreeWalker;
          Document.prototype.createTreeWalker = function(...args) {
            const walker = original.apply(this, args);
            const next = walker.nextNode.bind(walker);
            let count = 0;
            walker.nextNode = function() {
              const node = next();
              if (node) {
                count += 1; window.__maskWalk.nodes += 1;
                if (count > window.__maskWalk.maxNodes) window.__maskWalk.maxNodes = count;
              }
              return node;
            };
            window.__maskWalk.walks += 1;
            return walker;
          };
        }"""
    )
    page.reload(wait_until="domcontentloaded")
    wait_boot(page)
    page.wait_for_timeout(300)
    page.evaluate("() => { window.__maskWalk = { walks: 0, nodes: 0, maxNodes: 0 }; }")
    page.wait_for_timeout(2300)
    walk = page.evaluate("() => window.__maskWalk")
    body_nodes = page.evaluate("() => document.querySelectorAll('body *').length")
    check(walk["maxNodes"] < 80, f"dirty mask walked too many nodes: {walk}")
    check(walk["nodes"] < 200, f"dirty mask rescanned on clock ticks: {walk}")
    first_id = sorted(workspace["turbines"])[0]
    page.evaluate(
        """([station, unit]) => {
          const probe = document.createElement('div');
          probe.id = 'maskProbe';
          probe.textContent = station + ' / ' + unit;
          document.body.appendChild(probe);
        }""", [workspace["station"], first_id],
    )
    page.wait_for_timeout(120)
    probe_text = page.locator("#maskProbe").inner_text()
    check(workspace["station"] not in probe_text and first_id not in probe_text,
          f"dirty mask did not mask dynamic text: {probe_text}")
    check("示范风电场" in probe_text and "机组01" in probe_text,
          f"dirty mask dynamic alias mismatch: {probe_text}")
    assert_masked(page, workspace)
    result["dirty_mask"] = {"walks": walk["walks"], "nodes": walk["nodes"],
                            "max_nodes_per_walk": walk["maxNodes"], "body_elements": body_nodes,
                            "dynamic_masked": True}
    recorder.assert_clean("race suite")
    report["race_regressions"] = result
    report["race_console_errors"] = recorder.console
    context.close()


def original_style_suite(browser, base_url, workspace, report):
    """Classic blue-white skin in the unified client: layout, state and champion panel contract."""
    set_ui_preference(base_url, "atlas", "console")
    context = browser.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
    page = context.new_page()
    recorder = Recorder(page)
    page.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
    wait_boot(page)
    page.click('#waUiSwitch button[data-ui-choice="classic"]')
    page.wait_for_function(
        "() => document.body.dataset.ui==='classic' && !document.body.classList.contains('atlas-full') && "
        "document.querySelector('#classicAside').offsetWidth>0 && "
        "document.querySelector('#ciRun') && !document.querySelector('#ciRun').disabled",
        timeout=30000,
    )
    page.wait_for_timeout(400)
    check(page.locator("#classicHeader").is_visible() and not page.locator(".wa-header").is_visible(),
          "classic skin did not replace the avionics top bar")
    bg = page.evaluate("getComputedStyle(document.body).backgroundColor")
    check(bg not in ("rgb(0, 0, 0)", "rgba(0, 0, 0, 0)"), f"classic skin still black: {bg}")
    assert_masked(page, workspace)
    install_fetch_wrapper(page)
    set_fetch_rules(page, [{"path": "/api/atlas", "action": "champion_job", "dropMaxDiff": True}])
    page.click("#ciRun")
    page.wait_for_function(
        "() => { const panel=document.querySelector('#championInline'); "
        "const tag=panel.querySelector('.ci-actions .ci-tag.ok'); "
        "return tag && tag.textContent.includes('导出时验证最大差 —') && panel.querySelector('.ci-curve svg'); }",
        timeout=30000,
    )
    tag = page.locator("#championInline .ci-actions .ci-tag.ok").inner_text()
    check("导出时验证最大差 —" in tag, f"OriginalStyle missing diff label wrong: {tag}")
    check(page.locator("#ciLead option").count() == 24, "OriginalStyle should expose all 24 V7 output leads")
    check(page.locator("#ciLead").input_value() == "60", "OriginalStyle default V7 lead should remain 60 min")
    before = page.locator("#championInline .ci-curve polyline").get_attribute("points")
    calls_before = page.evaluate("() => window.__inferCalls || 0")
    page.select_option("#ciLead", "70")
    page.wait_for_timeout(150)
    after = page.locator("#championInline .ci-curve polyline").get_attribute("points")
    calls_after = page.evaluate("() => window.__inferCalls || 0")
    check(before and after and before != after, "OriginalStyle V7 lead switch did not update curve")
    check(calls_after == calls_before, "OriginalStyle lead switch reran inference instead of reusing result")
    check(page.locator("#championInline .ci-actions .ci-tag.ok").inner_text() == tag,
          "OriginalStyle lead switch changed reference diff label")
    page.locator('#ciTasks button[data-task="medium_term"]').click()
    page.wait_for_timeout(250)
    page.wait_for_function("() => { const b=document.querySelector('#ciRun'); return b && !b.disabled; }", timeout=10000)
    page.click("#ciRun")
    page.wait_for_function(
        "() => { const panel=document.querySelector('#championInline'); "
        "const tag=panel.querySelector('.ci-actions .ci-tag.ok'); "
        "return tag && tag.textContent.includes('导出时验证最大差') && panel.textContent.includes('10080 点') && panel.querySelector('#ciLead'); }",
        timeout=30000,
    )
    check(page.locator("#ciLead option").count() == 7, "OriginalStyle V33 should expose D+1 through D+7")
    mid_before = page.locator("#championInline .ci-curve polyline").get_attribute("points")
    mid_calls = page.evaluate("() => window.__inferCalls || 0")
    page.select_option("#ciLead", "1")
    page.wait_for_timeout(150)
    mid_after = page.locator("#championInline .ci-curve polyline").get_attribute("points")
    check(mid_before and mid_after and mid_before != mid_after, "OriginalStyle V33 lead switch did not update curve")
    check(page.evaluate("() => window.__inferCalls || 0") == mid_calls,
          "OriginalStyle V33 lead switch reran inference")
    page.click('#classicUiSwitch button[data-ui-choice="atlas"]')
    page.wait_for_function("() => document.body.dataset.ui==='atlas' && document.body.classList.contains('atlas-full')",
                           timeout=10000)
    recorder.assert_clean("OriginalStyle suite")
    result = {
        "v7_leads": 24, "v7_default": "60", "v7_switched": "70", "v7_reused_result": True,
        "v33_leads": 7, "v33_reused_result": True,
        "missing_diff_tag": tag, "masked": True, "classic_bg": bg, "unified_switch": True,
        "console_errors": recorder.console, "failed_requests": recorder.failed, "http_errors": recorder.http_errors,
    }
    report["race_regressions"]["original_style"] = result
    context.close()


def model_management_suite(browser, base_url, candidate_models_dir, report):
    """Register/export/switch the original 6 built-in + 4 external candidate models."""
    candidate_models_dir = Path(candidate_models_dir)
    files = sorted(p.name for p in candidate_models_dir.glob("*.wdmodel")) if candidate_models_dir.is_dir() else []
    check(files == sorted(CANDIDATE_MODEL_NAMES),
          f"candidate model dir must contain exactly {sorted(CANDIDATE_MODEL_NAMES)}: {candidate_models_dir}")
    expected = {}
    for name in CANDIDATE_MODEL_NAMES:
        path = candidate_models_dir / name
        pack = json.loads(path.read_bytes())
        expected[name] = {"path": path, "pack": pack, "version": pack["manifest"]["version"], "hash": pack["sha256"]}

    initial = http_json(base_url + "/api/registry")
    initial_packages = initial["packages"]
    check(len(initial_packages) == 6, f"initial built-in model count should be 6, got {len(initial_packages)}")
    builtin_versions = sorted(p["version"] for p in initial_packages)
    check(builtin_versions == sorted(["XGB-B", "GX-ultra-R4", "GX-ultra-R5", "ET-1", "GX-day-R4", "GX-day-R5"]),
          f"unexpected built-in versions: {builtin_versions}")
    defaults = {p["task"]: {"hash": p["hash"], "version": p["version"]}
                for p in initial_packages if p["active"]}
    check(defaults.get("ultra", {}).get("version") == "XGB-B" and defaults.get("day", {}).get("version") == "ET-1",
          f"unexpected initial defaults: {defaults}")

    set_ui_preference(base_url, "atlas", "console")
    context = browser.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
    page = context.new_page()
    recorder = Recorder(page)
    page.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
    wait_boot(page)
    page.wait_for_timeout(500)
    assert_masked(page, {"station": "\u65d7\u5f00\u98ce\u7535\u573a", "turbines": {}})
    page.click('#nav a[href="#models"]')
    wait_page(page, "models")
    page.wait_for_function("() => document.querySelectorAll('#registry tbody tr').length===6", timeout=15000)
    registered = 0
    for name in CANDIDATE_MODEL_NAMES:
        item = expected[name]
        page.wait_for_selector("#register", timeout=10000)
        page.set_input_files("#register", str(item["path"]))
        registered += 1
        page.wait_for_function(
            "([count, version]) => document.querySelectorAll('#registry tbody tr').length===count && "
            "(document.querySelector('#regMsg')?.textContent||'').includes(version)",
            arg=[6 + registered, item["version"]], timeout=20000,
        )
        info = http_json(base_url + "/api/registry")
        check(len(info["packages"]) == 6 + registered, "registry row count mismatch after candidate registration")
        current_defaults = {p["task"]: p["version"] for p in info["packages"] if p["active"]}
        check(current_defaults == {task: value["version"] for task, value in defaults.items()},
              f"registering {name} changed defaults: {current_defaults}")

    after_register = http_json(base_url + "/api/registry")
    versions = sorted(p["version"] for p in after_register["packages"])
    expected_versions = sorted(builtin_versions + [item["version"] for item in expected.values()])
    check(versions == expected_versions, f"6+4 versions mismatch: {versions}")

    exported = {}
    for name in CANDIDATE_MODEL_NAMES:
        item = expected[name]
        with page.expect_download(timeout=30000) as download_info:
            page.click(f'#registry button[data-download="{item["hash"]}"]')
        download = download_info.value
        saved = Path(download.path()).read_text(encoding="utf-8")
        parsed = json.loads(saved)
        check(parsed == item["pack"], f"exported {name} differs from original package")
        check(parsed["sha256"] == item["hash"], f"exported {name} hash mismatch")
        exported[name] = {"filename": download.suggested_filename, "version": item["version"], "hash": item["hash"]}

    switches = []
    for task, candidate_name in (("day", "day-R3.wdmodel"), ("ultra", "ultra-R3.wdmodel")):
        candidate_hash = expected[candidate_name]["hash"]
        candidate_version = expected[candidate_name]["version"]
        original_hash = defaults[task]["hash"]
        original_version = defaults[task]["version"]
        page.wait_for_selector(f'#registry button[data-use="{candidate_hash}"]', timeout=10000)
        page.click(f'#registry button[data-use="{candidate_hash}"]')
        wait_registry_active(base_url, task, candidate_version)
        page.wait_for_selector(f'#registry button[data-use="{original_hash}"]', timeout=10000)
        page.click(f'#registry button[data-use="{original_hash}"]')
        wait_registry_active(base_url, task, original_version)
        switches.append({"task": task, "candidate": candidate_version, "restored_default": original_version})

    final = http_json(base_url + "/api/registry")
    final_defaults = {p["task"]: p["version"] for p in final["packages"] if p["active"]}
    check(final_defaults == {task: value["version"] for task, value in defaults.items()},
          f"defaults not restored after switching: {final_defaults}")
    check(len(final["packages"]) == 10, "expected 6+4 package registry")

    # Shared model management UI switches to classic in-place without losing the
    # current page, registry rows or ten packages.
    page.click('#waUiSwitch button[data-ui-choice="classic"]')
    page.wait_for_function(
        "() => document.body.dataset.ui==='classic' && document.body.dataset.page==='models' && "
        "document.querySelectorAll('#registry tbody tr').length===10", timeout=15000,
    )
    original_rows = page.locator("#registry tbody tr").count()
    check(page.locator("#classicTitle").inner_text() == "模型管理",
          f"model management page changed across skin: {page.locator('#classicTitle').inner_text()}")
    page.click('#classicUiSwitch button[data-ui-choice="atlas"]')
    page.wait_for_function("() => document.body.dataset.ui==='atlas' && document.body.classList.contains('atlas-full')",
                           timeout=10000)
    recorder.assert_clean("model management suite")
    report["model_management"] = {
        "builtin_models": 6,
        "candidate_models": 4,
        "builtin_versions": builtin_versions,
        "candidate_versions": sorted(item["version"] for item in expected.values()),
        "initial_defaults": defaults,
        "restored_defaults": final_defaults,
        "registered_versions": sorted(item["version"] for item in expected.values()),
        "exported": exported,
        "switches": switches,
        "original_style_registry_rows": original_rows,
        "candidate_files": {name: str(expected[name]["path"].relative_to(ROOT))
                            if expected[name]["path"].is_relative_to(ROOT) else str(expected[name]["path"])
                            for name in CANDIDATE_MODEL_NAMES},
    }
    context.close()

def cockpit_suite(browser, base_url, workspace, report):
    """Restored original black avionics three-column prediction main view."""
    result = {}
    set_ui_preference(base_url, "atlas", "console")
    context = browser.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
    page = context.new_page()
    recorder = Recorder(page)
    install_champion_job_capture(page)

    def wait_cockpit_ready():
        page.wait_for_function(
            "() => document.querySelector('#title')?.textContent.includes('回放') && "
            "document.querySelector('#chart path') && "
            "document.querySelectorAll('#matrix .heat i').length>=24",
            timeout=30000,
        )
        page.wait_for_timeout(400)

    def energy_check(label, series=None):
        job = latest_done_job(page)
        check(job and job.get("result"), f"cockpit {label}: champion_job result was not captured")
        if series is None:
            series = job["result"].get("series") or {}
        expected = expected_energy_mwh(series)
        check(expected is not None, f"cockpit {label}: missing explicit backend step metadata: {series}")
        stats_text = page.locator("#stats").inner_text()
        actual = parse_energy_text(stats_text, label="预计电量")
        check(actual is not None and abs(actual - expected) < 0.051,
              f"cockpit {label}: energy {actual} != backend step energy {expected:.2f} ({stats_text})")
        return actual, expected, series

    page.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
    wait_boot(page)
    page.wait_for_selector('#waCockpit[href="/atlas-cockpit.html"]', timeout=10000)
    with page.expect_response(
        lambda response: response.url.endswith("/api/ui-preference")
        and response.request.method == "POST", timeout=10000,
    ):
        page.click("#waCockpit")
    page.wait_for_function("() => document.body.classList.contains('cockpit-active')", timeout=10000)
    page.wait_for_function(
        "() => { const f=document.querySelector('#cockpitFrame'); "
        "return f && f.contentWindow && f.contentDocument && f.contentDocument.querySelector('#chart path'); }",
        timeout=30000,
    )
    check(page.url.rstrip('/').endswith('/atlas.html'), "cockpit entry should stay in the unified client")
    wait_preference(base_url, "atlas", "cockpit")
    page.wait_for_timeout(200)
    # Detailed cockpit functional regression uses the same standalone cockpit route/assets.
    page.goto(base_url + "/atlas-cockpit.html", wait_until="domcontentloaded")
    wait_cockpit_ready()
    check(page.evaluate("getComputedStyle(document.body).backgroundColor") == "rgb(0, 0, 0)",
          "cockpit view is not the black avionics surface")
    check(page.evaluate("document.documentElement.scrollWidth <= innerWidth"),
          "cockpit view overflows horizontally")
    assert_masked(page, workspace)
    # Cockpit masking must be dirty-node only and clock ticks must not trigger full-document walks.
    probe_station = workspace.get("station") or "十机风电场"
    walk = page.evaluate(
        """async (stationName) => {
          let walks = 0, nodes = 0;
          const original = Document.prototype.createTreeWalker;
          Document.prototype.createTreeWalker = function (...args) {
            walks += 1;
            const w = original.apply(this, args);
            const next = w.nextNode.bind(w);
            w.nextNode = function () { nodes += 1; return next(); };
            return w;
          };
          const probe = document.createElement('p');
          probe.id = 'cockpitMaskProbe';
          probe.textContent = stationName + ' F01 24.75';
          document.body.appendChild(probe);
          await new Promise(resolve => setTimeout(resolve, 2300));
          Document.prototype.createTreeWalker = original;
          return {walks, nodes, probe: probe.textContent};
        }""",
        probe_station,
    )
    check(walk["nodes"] < 200, f"cockpit dirty mask rescanned on clock ticks: {walk}")
    check(probe_station not in walk["probe"] and "F01" not in walk["probe"]
          and "24.75" not in walk["probe"], f"cockpit dynamic text not masked: {walk}")
    result["dirty_mask"] = walk
    geometry = page.evaluate(
        """() => {
          const rect = sel => { const r = document.querySelector(sel).getBoundingClientRect();
            return {left: r.left, right: r.right, top: r.top, bottom: r.bottom, width: r.width, height: r.height}; };
          return {station: rect('#station'), center: rect('#center'), aside: rect('#aside'), matrix: rect('#matrix')};
        }"""
    )
    check(geometry["station"]["right"] <= geometry["center"]["left"] + 2
          and geometry["aside"]["left"] >= geometry["center"]["right"] - 2,
          f"cockpit three-column layout not side-by-side: {geometry}")
    check(geometry["station"]["width"] > 80 and geometry["center"]["width"] > 300
          and geometry["aside"]["width"] > 80, f"cockpit columns collapsed: {geometry}")
    check(page.locator("#matrix .heat i").count() >= 168, "cockpit validation replay heatmap missing")
    first_heat = page.locator("#matrix .heat i[data-info]").first
    heat_info = first_heat.get_attribute("data-info")
    first_heat.hover()
    page.wait_for_timeout(120)
    check(heat_info in page.locator("#read").inner_text(),
          f"cockpit heatmap hover did not update readout: {page.locator('#read').inner_text()}")
    result["replay_day_ahead"] = {
        "title": page.locator("#title").inner_text(),
        "heat_cells": page.locator("#matrix .heat i").count(),
        "heat_hover": heat_info,
        "left_validation_days": "验证期日均准确率" in page.locator("#leftBottom").inner_text(),
    }

    # Ultra-short replay lead control must reload a different validation curve.
    page.click('#nav button[data-task="ultra_short"]')
    page.wait_for_function(
        "() => !document.querySelector('#leadBox').hidden && "
        "document.querySelector('#duration').textContent==='60 分钟' && "
        "document.querySelector('#title').textContent.includes('超短期')", timeout=15000,
    )
    page.wait_for_timeout(300)
    before_ultra = page.locator("#chart").inner_html()
    page.click("#next")
    page.wait_for_function(
        "prev => document.querySelector('#duration').textContent==='70 分钟' && "
        "document.querySelector('#chart').innerHTML !== prev", arg=before_ultra, timeout=15000,
    )
    check(page.locator("#matrix .heat i").count() >= 168, "ultra replay heatmap missing after lead change")
    result["replay_ultra_leads"] = {"default": "60", "switched": "70", "curve_changed": True}

    # Medium-term replay uses D+1..D+7 schedule chips.
    page.click('#nav button[data-task="medium_term"]')
    page.wait_for_function(
        "() => !document.querySelector('#days').hidden && "
        "document.querySelectorAll('#days button').length===7 && "
        "document.querySelector('#days button.on').textContent==='D+4'", timeout=15000,
    )
    page.wait_for_timeout(300)
    before_medium = page.locator("#chart").inner_html()
    page.click('#days button[value="2"]')
    page.wait_for_function(
        "prev => document.querySelector('#days button.on').textContent==='D+2' && "
        "document.querySelector('#chart').innerHTML !== prev", arg=before_medium, timeout=15000,
    )
    result["replay_medium_leads"] = {"chips": 7, "default": "D+4", "switched": "D+2", "curve_changed": True}

    # V7 fixed inference: returned curve, 24 lead choices, reuse without rerun.
    page.click('#nav button[data-task="ultra_short"]')
    page.wait_for_timeout(300)
    page.click('#modeSwitch button[data-mode="run"]')
    page.wait_for_function(
        "() => document.querySelector('#runInfer') && !document.querySelector('#runInfer').disabled && "
        "document.querySelector('#choice').value==='2025-10-20'", timeout=15000,
    )
    infer_requests = []
    page.on("request", lambda request: infer_requests.append(request.post_data or "")
            if "/api/atlas" in request.url and '"champion_infer"' in (request.post_data or "") else None)
    page.click("#runInfer")
    page.wait_for_function(
        "() => { const p=document.querySelector('#rightBottom'); "
        "return p && p.textContent.includes('可携带模型推理完成') && p.querySelector('#inferLead') && "
        "document.querySelector('#sub').textContent.includes('当前提前量 60 分钟') && "
        "document.querySelector('#chart path'); }", timeout=60000,
    )
    page.wait_for_timeout(300)
    check(page.locator("#inferLead option").count() == 24, "cockpit V7 fixed should expose 24 leads")
    check(page.locator("#inferLead").input_value() == "60", "cockpit V7 fixed default lead should be 60")
    check("导出时验证最大差 0.0007 kW" in page.locator("#sub").inner_text(),
          f"cockpit V7 reference diff label missing: {page.locator('#sub').inner_text()}")
    v7_energy, _, v7_series = energy_check("V7_fixed")
    check(v7_series.get("step_minutes") == 10 and abs(v7_series.get("step_hours") - 1 / 6) < 1e-9,
          f"cockpit V7 backend step must be 10 min / 1/6 h: {v7_series}")
    check(abs(v7_energy - 305.5) <= 0.1, f"cockpit V7 fixed energy expected 305.5, got {v7_energy}")
    before_fixed = page.locator("#chart").inner_html()
    calls_before = len(infer_requests)
    page.select_option("#inferLead", "70")
    page.wait_for_function(
        "prev => document.querySelector('#sub').textContent.includes('当前提前量 70 分钟') && "
        "document.querySelector('#chart').innerHTML !== prev", arg=before_fixed, timeout=10000,
    )
    check(len(infer_requests) == calls_before, "cockpit V7 lead switch reran inference instead of reusing result")
    v7_job70 = latest_done_job(page)
    v7_70_energy, _, _ = energy_check("V7_fixed_70", v7_job70["result"]["series_by_lead"]["70"])
    result["V7_fixed"] = {
        "leads": 24, "default": "60", "switched": "70", "curve_changed": True, "reused_result": True,
        "energy_mwh": v7_energy, "energy_mwh_70": v7_70_energy,
        "step_minutes": v7_series.get("step_minutes"), "step_hours": v7_series.get("step_hours"),
    }

    # V7 simulated live issue: single 24-step future curve, no lead split.
    page.select_option("#choice", "2025-10-21")
    page.wait_for_function(
        "() => document.querySelector('#rightBottom').textContent.includes('模拟实时起报就绪') && "
        "!document.querySelector('#runInfer').disabled", timeout=15000,
    )
    page.click("#runInfer")
    page.wait_for_function(
        "() => { const p=document.querySelector('#rightBottom'), t=document.querySelector('#sub'); "
        "return p && p.textContent.includes('可携带模型推理完成') && p.textContent.includes('模拟实时起报') && "
        "t && t.textContent.includes('未来 24 步') && t.textContent.includes('保留 24 步') && "
        "!p.querySelector('#inferLead') && document.querySelector('#chart path'); }", timeout=60000,
    )
    check("导出时验证最大差 0.0004 kW" in page.locator("#sub").inner_text(),
          f"cockpit V7 live reference diff label missing: {page.locator('#sub').inner_text()}")
    check(page.locator("#matrix .heat i").count() >= 24, "cockpit V7 live hourly heatmap missing")
    v7_live_energy, _, v7_live_series = energy_check("V7_simulated_live")
    check(v7_live_series.get("step_minutes") == 10
          and abs(v7_live_series.get("step_hours") - 1 / 6) < 1e-9,
          f"cockpit V7 live backend step must be 10 min / 1/6 h: {v7_live_series}")
    check(abs(v7_live_energy - 56.3) <= 0.1, f"cockpit V7 live energy expected 56.3, got {v7_live_energy}")
    result["V7_simulated_live"] = {
        "live_steps": 24, "no_lead_split": True,
        "sub": page.locator("#sub").inner_text(),
        "energy_mwh": v7_live_energy, "step_minutes": v7_live_series.get("step_minutes"),
    }

    # V38 day-ahead inference curve.
    page.click('#nav button[data-task="day_ahead"]')
    page.wait_for_function(
        "() => document.querySelector('#runInfer') && !document.querySelector('#runInfer').disabled && "
        "document.querySelector('#choice').value==='2026-04-19' && "
        "document.querySelector('#title').textContent.includes('日前')", timeout=15000,
    )
    page.click("#runInfer")
    page.wait_for_function(
        "() => { const p=document.querySelector('#rightBottom'), t=document.querySelector('#sub'); "
        "return p && p.textContent.includes('可携带模型推理完成') && "
        "t && t.textContent.includes('导出时验证最大差 0.0061 kW') && document.querySelector('#chart path'); }",
        timeout=60000,
    )
    page.wait_for_timeout(250)
    check(not page.locator("#inferLead").count(), "cockpit V38 day-ahead should not show a multi-lead selector")
    v38_energy, _, v38_series = energy_check("V38_day_ahead")
    check(v38_series.get("step_minutes") == 60 and v38_series.get("step_hours") == 1.0,
          f"cockpit V38 backend step must be hourly 1 h: {v38_series}")
    check(v38_series.get("lead_unit") == "day" and v38_series.get("lead_days") == 0
          and "lead_minutes" not in v38_series, f"cockpit V38 lead metadata mislabeled: {v38_series}")
    check(abs(v38_energy - 68.3) <= 0.1, f"cockpit V38 energy expected 68.3, got {v38_energy}")
    result["V38_day_ahead"] = {
        "sub": page.locator("#sub").inner_text(),
        "stats": page.locator("#stats").inner_text().replace("\n", " | "),
        "chart_paths": page.locator("#chart path").count(),
        "energy_mwh": v38_energy, "step_minutes": v38_series.get("step_minutes"),
    }

    # V33 medium-term inference curve with 7 leads, default D+4, switch to D+1 without rerun.
    page.click('#nav button[data-task="medium_term"]')
    page.wait_for_function(
        "() => document.querySelector('#runInfer') && !document.querySelector('#runInfer').disabled && "
        "document.querySelector('#choice').value==='2026-04-19' && "
        "document.querySelector('#title').textContent.includes('中期七日')", timeout=15000,
    )
    page.click("#runInfer")
    page.wait_for_function(
        "() => { const p=document.querySelector('#rightBottom'), t=document.querySelector('#sub'); "
        "return p && p.textContent.includes('可携带模型推理完成') && p.querySelector('#inferLead') && "
        "t && t.textContent.includes('导出时验证最大差 0.0317 kW') && document.querySelector('#chart path'); }",
        timeout=60000,
    )
    page.wait_for_timeout(250)
    check(page.locator("#inferLead option").count() == 7, "cockpit V33 should expose 7 leads")
    check(page.locator("#inferLead").input_value() == "4", "cockpit V33 default lead should be D+4")
    v33_energy, _, v33_series = energy_check("V33_medium_term")
    check(v33_series.get("step_minutes") == 60 and v33_series.get("step_hours") == 1.0,
          f"cockpit V33 backend step must be hourly 1 h: {v33_series}")
    check(v33_series.get("lead_unit") == "day" and v33_series.get("lead_days") == 4
          and "lead_minutes" not in v33_series, f"cockpit V33 lead metadata mislabeled: {v33_series}")
    check(abs(v33_energy - 67.5) <= 0.1, f"cockpit V33 D+4 energy expected 67.5, got {v33_energy}")
    before_medium_run = page.locator("#chart").inner_html()
    calls_before = len(infer_requests)
    page.select_option("#inferLead", "1")
    page.wait_for_function(
        "prev => document.querySelector('#sub').textContent.includes('当前提前日 D+1') && "
        "document.querySelector('#chart').innerHTML !== prev", arg=before_medium_run, timeout=10000,
    )
    check(len(infer_requests) == calls_before, "cockpit V33 lead switch reran inference instead of reusing result")
    v33_job = latest_done_job(page)
    v33_d1_energy, _, _ = energy_check("V33_medium_term_D1", v33_job["result"]["series_by_lead"]["1"])
    result["V33_medium_term"] = {
        "leads": 7, "default": "D+4", "switched": "D+1", "curve_changed": True,
        "reused_result": True, "sub": page.locator("#sub").inner_text(),
        "energy_mwh": v33_energy, "energy_mwh_d1": v33_d1_energy,
        "step_minutes": v33_series.get("step_minutes"),
    }
    recorder.assert_clean("cockpit full flow")

    # Task isolation: an ultra-short submission finishing after switching to day-ahead
    # must stay in its own context and not leak into the day-ahead panel.
    page.goto(base_url + "/atlas-cockpit.html", wait_until="domcontentloaded")
    wait_cockpit_ready()
    install_fetch_wrapper(page)
    set_fetch_rules(page, [{"path": "/api/atlas", "action": "champion_job", "delay": 80}])
    page.click('#nav button[data-task="ultra_short"]')
    page.wait_for_function("() => document.querySelector('#title').textContent.includes('超短期')", timeout=15000)
    page.wait_for_timeout(200)
    page.click('#modeSwitch button[data-mode="run"]')
    page.wait_for_function("() => document.querySelector('#runInfer') && !document.querySelector('#runInfer').disabled",
                           timeout=15000)
    page.click("#runInfer")
    page.click('#nav button[data-task="day_ahead"]')
    page.wait_for_function("() => (window.__championDone || 0) >= 1 && "
                           "document.querySelector('#title').textContent.includes('日前')", timeout=30000)
    page.wait_for_timeout(250)
    day_title = page.locator("#title").inner_text()
    day_right = page.locator("#rightBottom").inner_text()
    check("可携带模型推理完成" not in day_right and "导出时验证最大差 0." not in day_right,
          f"cockpit stale ultra-short result leaked into day-ahead panel: {day_right[:400]}")
    check("日前预测试算" in day_title, f"cockpit day-ahead context title wrong: {day_title}")
    page.click('#nav button[data-task="ultra_short"]')
    page.wait_for_function(
        "() => { const p=document.querySelector('#rightBottom'); "
        "return p && p.textContent.includes('可携带模型推理完成') && p.querySelector('#inferLead') && "
        "document.querySelector('#sub').textContent.includes('导出时验证最大差 0.0007 kW'); }",
        timeout=15000,
    )
    result["task_isolation"] = {
        "day_panel_clean": True,
        "restored_ultra_short_result": page.locator("#sub").inner_text(),
    }
    recorder.assert_clean("cockpit task isolation")
    context.close()

    # Responsive check of the restored three-column main view.
    responsive = {}
    for vw, vh in ((1093, 614), (911, 512)):
        vctx = browser.new_context(viewport={"width": vw, "height": vh})
        vpage = vctx.new_page()
        vr = Recorder(vpage)
        vpage.goto(base_url + "/atlas-cockpit.html", wait_until="domcontentloaded")
        vpage.wait_for_function(
            "() => document.querySelector('#chart path') && document.querySelectorAll('#matrix .heat i').length>=24",
            timeout=30000,
        )
        vpage.wait_for_timeout(350)
        check(vpage.evaluate("getComputedStyle(document.body).backgroundColor") == "rgb(0, 0, 0)",
              f"cockpit {vw}x{vh}: not black surface")
        check(vpage.evaluate("document.documentElement.scrollWidth <= innerWidth"),
              f"cockpit {vw}x{vh}: horizontal overflow")
        assert_masked(vpage, workspace)
        vr.assert_clean(f"cockpit {vw}x{vh}")
        responsive[f"{vw}x{vh}"] = {
            "title": vpage.locator("#title").inner_text(),
            "heat_cells": vpage.locator("#matrix .heat i").count(),
            "overflow": False,
        }
        vctx.close()
    result["responsive"] = responsive
    report["cockpit_view"] = result


def unified_client_suite(browser, base_url, workspace, candidate, report, screenshots_dir):
    """Unified client: three-entry switching, state preservation, in-progress jobs,
    cross-port restart preference and demo/workspace isolation."""
    result = {}
    set_ui_preference(base_url, "atlas", "console")

    def wait_ui(page, ui, timeout=15000):
        page.wait_for_function("(ui) => document.body.dataset.ui===ui", arg=ui, timeout=timeout)

    def wait_pref(base_url_value, ui, atlas_view=None, timeout=5000):
        deadline = time.time() + timeout / 1000
        while time.time() < deadline:
            pref = get_ui_preference(base_url_value)
            if pref.get("ui") == ui and (atlas_view is None or pref.get("atlas_view") == atlas_view):
                return pref
            time.sleep(0.05)
        pref = get_ui_preference(base_url_value)
        check(pref.get("ui") == ui and (atlas_view is None or pref.get("atlas_view") == atlas_view),
              f"preference did not persist: expected {ui}/{atlas_view}, got {pref}")
        return pref

    # 1) Initial default and three-entry mutual switching, without page reloads.
    context = browser.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
    page = context.new_page()
    recorder = Recorder(page)
    page.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
    wait_boot(page)
    wait_ui(page, "atlas")
    check(page.locator("#waUiSwitch button[data-ui-choice]").count() == 2
          and "风迹航电" in page.locator("#waUiSwitch").inner_text()
          and "WindDesk 经典" in page.locator("#waUiSwitch").inner_text(),
          "WebStyle top bar missing unified two-way switch")
    check(page.locator(".wa-header").is_visible() and not page.locator("#classicAside").is_visible(),
          "initial client did not default to black avionics UI")
    page.evaluate("() => { window.__winddeskSentinel = 'same-document'; }")
    page.click('#nav a[href="#forecast"]')
    wait_page(page, "forecast")
    page.click("#da")
    page.wait_for_function("() => document.querySelector('#da').className==='on' && "
                           "document.querySelector('#date') && document.querySelector('#date').options.length>0",
                           timeout=20000)
    page.wait_for_timeout(350)
    page.select_option("#target", "F05")
    page.wait_for_function("() => document.querySelector('#method') && document.querySelector('#method').options.length>0",
                           timeout=10000)
    if page.locator("#method option").count() > 1:
        page.select_option("#method", index=1)
    if page.locator("#actual").is_checked():
        page.uncheck("#actual")
    date_before = page.locator("#date").input_value()
    method_before = page.locator("#method").input_value()
    check(bool(date_before), "forecast date not ready")
    # Classic toggle from WebStyle top bar: same route/task/inputs preserved.
    page.click('#waUiSwitch button[data-ui-choice="classic"]')
    wait_ui(page, "classic")
    page.wait_for_function(
        "() => document.body.dataset.page==='forecast' && "
        "document.querySelector('#classicTitle').textContent==='功率预测' && "
        "document.querySelector('#classicHeader').offsetParent!==null && "
        "document.querySelector('#classicAside').offsetWidth>0", timeout=10000,
    )
    check(page.evaluate("() => window.__winddeskSentinel === 'same-document'"),
          "classic switch reloaded the page instead of in-place reskin")
    check(page.locator("#da").get_attribute("class") == "on"
          and page.locator("#target").input_value() == "F05"
          and page.locator("#date").input_value() == date_before
          and page.locator("#method").input_value() == method_before
          and not page.locator("#actual").is_checked(),
          "classic switch lost current page/task/date/target/method inputs")
    check(not page.locator(".wa-header").is_visible()
          and page.evaluate("getComputedStyle(document.body).backgroundColor") not in ("rgb(0, 0, 0)", "rgba(0, 0, 0, 0)"),
          "classic skin visuals or chrome not applied")
    wait_pref(base_url, "classic", "console")
    # Back to avionics: state and DOM identity preserved.
    page.click('#classicUiSwitch button[data-ui-choice="atlas"]')
    wait_ui(page, "atlas")
    page.wait_for_function("() => document.body.dataset.page==='forecast' && "
                           "document.querySelector('#target').value==='F05'", timeout=10000)
    check(page.evaluate("() => window.__winddeskSentinel === 'same-document'"),
          "atlas switch reloaded the page instead of in-place reskin")
    check(page.locator("#date").input_value() == date_before and page.locator("#da").get_attribute("class") == "on"
          and page.locator("#method").input_value() == method_before
          and not page.locator("#actual").is_checked(),
          "atlas switch lost forecast inputs/date/task")
    wait_pref(base_url, "atlas", "console")
    # Saved batch state preserved across skin switch.
    page.click('#nav a[href="#dashboard"]')
    wait_page(page, "dashboard")
    page.wait_for_function("() => !document.querySelector('#quickRun').disabled", timeout=10000)
    page.click("#quickRun")
    page.wait_for_function(
        "() => /已保存批次|已复用批次/.test(document.querySelector('#jobState').textContent||'')",
        timeout=60000,
    )
    page.wait_for_timeout(400)
    saved_source = page.locator("#sourceTag").inner_text()
    saved_pick = page.locator("#recordsPick").input_value()
    check("本机预测" in saved_source, f"quick run did not create/open saved batch: {saved_source}")
    page.click('#waUiSwitch button[data-ui-choice="classic"]')
    wait_ui(page, "classic")
    page.wait_for_function(
        "() => document.body.dataset.page==='dashboard' && "
        "(document.querySelector('#sourceTag').textContent||'').includes('本机预测') && "
        "!document.querySelector('#trace').hidden", timeout=10000,
    )
    check(page.locator("#recordsPick").input_value() == saved_pick and page.locator("#source").input_value() == "saved",
          "skin switch lost saved batch/source selection")
    page.click('#classicUiSwitch button[data-ui-choice="atlas"]')
    wait_ui(page, "atlas")
    check(page.locator("#recordsPick").input_value() == saved_pick and "本机预测" in page.locator("#sourceTag").inner_text(),
          "atlas switch lost saved batch state")
    # Cockpit layer: enter in-place, switch classic from its top bar, return to
    # the same kept-alive cockpit, then switch back to full console.
    page.click('#nav a[href="#forecast"]')
    wait_page(page, "forecast")
    page.click("#waCockpit")
    page.wait_for_function("() => document.body.classList.contains('cockpit-active')", timeout=10000)
    page.wait_for_function(
        "() => { const f=document.querySelector('#cockpitFrame'); return f && f.contentWindow && "
        "f.contentDocument && f.contentDocument.querySelector('#chart path'); }", timeout=30000,
    )
    check("/atlas.html" in page.url and "/atlas-cockpit.html" not in page.url,
          f"cockpit opened via navigation instead of unified layer: {page.url}")
    if screenshots_dir is not None:
        shot = Path(screenshots_dir) / "unified-cockpit-1366x768.png"
        shot.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(shot), full_page=False)
        result["cockpit_screenshot"] = str(shot)
    frame = page.frame_locator("#cockpitFrame")
    check(frame.locator("#cockpitUiSwitch button").count() == 2
          and "风迹航电" in frame.locator("#cockpitUiSwitch").inner_text()
          and "WindDesk 经典" in frame.locator("#cockpitUiSwitch").inner_text(),
          "cockpit top bar missing unified two-way switch")
    wait_pref(base_url, "atlas", "cockpit")
    frame.locator('#cockpitUiSwitch button[data-ui-choice="classic"]').click()
    wait_ui(page, "classic")
    page.wait_for_function("() => !document.body.classList.contains('cockpit-active') && "
                           "document.querySelector('#cockpitFrameWrap').hidden", timeout=10000)
    check(page.evaluate("() => window.__winddeskSentinel === 'same-document'"),
          "cockpit -> classic switch reloaded page")
    page.click('#classicUiSwitch button[data-ui-choice="atlas"]')
    wait_ui(page, "atlas")
    page.wait_for_function("() => document.body.classList.contains('cockpit-active') && "
                           "!document.querySelector('#cockpitFrameWrap').hidden", timeout=10000)
    frame = page.frame_locator("#cockpitFrame")
    frame.locator("#title").wait_for(timeout=10000)
    cockpit_title = frame.locator("#title").inner_text()
    check("日前" in cockpit_title, f"cockpit job/view state lost after skin round-trip: {cockpit_title}")
    frame.locator("#fullConsoleLink").click()
    page.wait_for_function("() => !document.body.classList.contains('cockpit-active') && "
                           "document.querySelector('#appShell').offsetParent!==null", timeout=10000)
    wait_pref(base_url, "atlas", "console")
    check(page.evaluate("() => window.__winddeskSentinel === 'same-document'"),
          "cockpit -> full console escaped the unified client")
    recorder.assert_clean("unified switching and state preservation")
    result["switching_state"] = {
        "three_entries": ["classic", "atlas_console", "cockpit"],
        "switches": ["wa_classic", "classic_atlas", "cockpit_classic", "classic_cockpit_restore",
                     "cockpit_full_console"],
        "same_document": True, "forecast_task_date_target_preserved": True,
        "saved_batch_preserved": True, "cockpit_return_preserved": True,
        "cockpit_restored_title": cockpit_title,
    }
    context.close()

    # 2) In-progress inference while switching classic/avionics: no rerun/loss.
    set_ui_preference(base_url, "atlas", "console")
    context = browser.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
    page = context.new_page()
    recorder = Recorder(page)
    page.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
    wait_boot(page)
    page.click('#nav a[href="#forecast"]')
    wait_page(page, "forecast")
    wait_ui(page, "atlas")
    install_fetch_wrapper(page)
    set_fetch_rules(page, [{"path": "/api/atlas", "action": "champion_job", "delay": 350}])
    infer_requests = []
    page.on("request", lambda request: infer_requests.append(request.post_data or "")
            if "/api/atlas" in request.url and '"champion_infer"' in (request.post_data or "") else None)
    page.wait_for_function("() => { const b=document.querySelector('#ciRun'); return b && !b.disabled; }",
                           timeout=15000)
    page.click("#ciRun")
    page.wait_for_function("() => (document.querySelector('#championInline')?.textContent||'').includes('推理任务已启动')",
                           timeout=10000)
    page.click('#waUiSwitch button[data-ui-choice="classic"]')
    wait_ui(page, "classic")
    check(len(infer_requests) == 1, "in-progress switch did not submit exactly one inference")
    page.wait_for_function(
        "() => { const p=document.querySelector('#championInline'); "
        "return p && p.textContent.includes('可携带模型推理完成') && p.querySelector('.ci-curve svg') && "
        "p.textContent.includes('305.5 MWh'); }", timeout=60000,
    )
    check("导出时验证最大差 0.0007 kW" in page.locator("#championInline").inner_text(),
          "in-progress result did not finish in classic skin")
    check(len(infer_requests) == 1, "switching mid-inference reran the job")
    page.click('#classicUiSwitch button[data-ui-choice="atlas"]')
    wait_ui(page, "atlas")
    page.wait_for_function("() => { const p=document.querySelector('#championInline'); "
                           "return p && p.textContent.includes('305.5 MWh') && p.querySelector('.ci-curve svg'); }",
                           timeout=10000)
    check(len(infer_requests) == 1, "returning to avionics reran inference")
    recorder.assert_clean("unified in-progress inference switch")
    result["in_progress_switch"] = {
        "infer_requests": len(infer_requests), "classic_completed": True,
        "energy_mwh": 305.5, "no_rerun": True,
    }
    context.close()

    # 3) Cockpit in-progress switch: run inside iframe, switch classic mid-job,
    # return to cockpit and confirm same result, no rerun.
    set_ui_preference(base_url, "atlas", "console")
    context = browser.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
    page = context.new_page()
    recorder = Recorder(page)
    page.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
    wait_boot(page)
    page.click("#waCockpit")
    page.wait_for_function("() => document.body.classList.contains('cockpit-active')", timeout=10000)
    page.wait_for_function(
        "() => { const f=document.querySelector('#cockpitFrame'); return f && f.contentDocument && "
        "f.contentDocument.querySelector('#chart path'); }", timeout=30000,
    )
    frame = page.frame_locator("#cockpitFrame")
    frame.locator('#nav button[data-task="ultra_short"]').click()
    frame.locator('#modeSwitch button[data-mode="run"]').wait_for(timeout=15000)
    frame.locator('#modeSwitch button[data-mode="run"]').click()
    frame.locator("#runInfer").wait_for(timeout=15000)
    frame.locator("#runInfer").click()
    frame.locator("#inferLead").wait_for(timeout=60000)
    frame.locator("#stats").wait_for()
    sub_before = frame.locator("#sub").inner_text()
    check("305.5" in frame.locator("#stats").inner_text(), "cockpit V7 energy missing before switch")
    frame.locator('#cockpitUiSwitch button[data-ui-choice="classic"]').click()
    wait_ui(page, "classic")
    page.wait_for_timeout(300)
    page.click('#classicUiSwitch button[data-ui-choice="atlas"]')
    wait_ui(page, "atlas")
    page.wait_for_function("() => document.body.classList.contains('cockpit-active') && "
                           "!document.querySelector('#cockpitFrameWrap').hidden", timeout=10000)
    frame = page.frame_locator("#cockpitFrame")
    check(frame.locator("#sub").inner_text() == sub_before and
          "305.5" in frame.locator("#stats").inner_text(),
          "cockpit result changed after classic round-trip")
    result["cockpit_state_switch"] = {"sub_preserved": True, "energy_mwh": 305.5}
    recorder.assert_clean("unified cockpit state switch")
    context.close()

    # 4) Cross-random-port restart preference + demo/workspace isolation.
    restart_work = Path(tempfile.mkdtemp(prefix="winddesk-unified-restart-"))
    server = None
    try:
        server, base_one, _ = start_server(candidate, restart_work, demo=True)
        check(get_ui_preference(base_one) == {"ui": "atlas", "atlas_view": "console"},
              "fresh demo workspace should default to avionics")
        context = browser.new_context(viewport={"width": 1366, "height": 768})
        page = context.new_page()
        page.goto(base_one + "/atlas.html", wait_until="domcontentloaded")
        wait_boot(page)
        wait_ui(page, "atlas")
        page.click('#waUiSwitch button[data-ui-choice="classic"]')
        wait_ui(page, "classic")
        wait_pref(base_one, "classic", "console")
        context.close()
        stop_server(server)
        server = None
        # Restart on a guaranteed new random port and verify classic is restored.
        base_two = None
        for _ in range(4):
            server, candidate_base, _ = start_server(candidate, restart_work, demo=True)
            if candidate_base != base_one:
                base_two = candidate_base
                break
            stop_server(server)
            server = None
        check(base_two and base_two != base_one, "restart did not change random port")
        context = browser.new_context(viewport={"width": 1366, "height": 768})
        page = context.new_page()
        page.goto(base_two + "/atlas.html", wait_until="domcontentloaded")
        wait_boot(page)
        page.wait_for_function(
            "() => document.body.dataset.ui==='classic' && document.body.classList.contains('ui-classic') && "
            "document.querySelector('#classicAside').offsetWidth>0", timeout=15000,
        )
        check(page.evaluate("getComputedStyle(document.body).backgroundColor") not in ("rgb(0, 0, 0)", "rgba(0, 0, 0, 0)"),
              "restart with classic preference did not render classic blue-white")
        # Persist cockpit as last avionics view, then restart again.
        page.click('#classicUiSwitch button[data-ui-choice="atlas"]')
        wait_ui(page, "atlas")
        page.click("#waCockpit")
        page.wait_for_function("() => document.body.classList.contains('cockpit-active')", timeout=10000)
        page.wait_for_function(
            "() => { const f=document.querySelector('#cockpitFrame'); return f && f.contentDocument && "
            "f.contentDocument.querySelector('#chart path'); }", timeout=30000,
        )
        wait_pref(base_two, "atlas", "cockpit")
        context.close()
        stop_server(server)
        server = None

        def restart_on_new_port(previous, demo=True):
            for _ in range(4):
                proc, url, _ready = start_server(candidate, restart_work, demo=demo)
                if url != previous:
                    return proc, url
                stop_server(proc)
            raise AssertionError("could not allocate a different random port")

        server, base_three = restart_on_new_port(base_two, demo=True)
        context = browser.new_context(viewport={"width": 1366, "height": 768})
        page = context.new_page()
        page.goto(base_three + "/atlas.html", wait_until="domcontentloaded")
        wait_boot(page)
        wait_ui(page, "atlas")
        page.wait_for_function("() => document.body.classList.contains('cockpit-active')", timeout=15000)
        page.wait_for_function(
            "() => { const f=document.querySelector('#cockpitFrame'); return f && f.contentDocument && "
            "f.contentDocument.querySelector('#chart path'); }", timeout=30000,
        )
        context.close()
        stop_server(server)
        server = None

        # Workspace mode under the same LOCALAPPDATA has its own preference file
        # because DB.parent is WindDesk-Atlas vs WindDesk-Atlas-History.
        server, workspace_base, _ = start_server(candidate, restart_work, demo=False)
        workspace_pref = get_ui_preference(workspace_base)
        check(workspace_pref == {"ui": "atlas", "atlas_view": "console"},
              f"workspace preference leaked from demo workspace: {workspace_pref}")
        context = browser.new_context(viewport={"width": 1366, "height": 768})
        page = context.new_page()
        page.goto(workspace_base + "/atlas.html", wait_until="domcontentloaded")
        wait_boot(page)
        wait_ui(page, "atlas")
        check(not page.locator("#classicAside").is_visible(), "workspace should default to avionics")
        page.click('#waUiSwitch button[data-ui-choice="classic"]')
        wait_ui(page, "classic")
        wait_pref(workspace_base, "classic", "console")
        context.close()
        check(get_ui_preference(workspace_base)["ui"] == "classic", "workspace preference did not persist")
        stop_server(server)
        server = None
        # Re-open demo database: its atlas/cockpit preference must not be touched.
        check((restart_work / "localappdata" / "WindDesk-Atlas-History" / "ui_preference.json").is_file()
              and (restart_work / "localappdata" / "WindDesk-Atlas" / "ui_preference.json").is_file(),
              "isolation preference files missing")
        server, base_four = restart_on_new_port(base_three, demo=True)
        demo_pref = get_ui_preference(base_four)
        check(demo_pref == {"ui": "atlas", "atlas_view": "cockpit"},
              f"workspace preference affected demo preference: {demo_pref}")
        stop_server(server)
        server = None
        result["restart_persistence"] = {
            "ports": [base_one, base_two, base_three, base_four],
            "fresh_default": "atlas/console",
            "classic_restored_after_restart": True,
            "cockpit_view_restored_after_restart": True,
            "demo_workspace_isolated": True,
            "demo_preference": demo_pref,
            "workspace_preference": "classic/console",
        }
    finally:
        if server is not None:
            stop_server(server)
        shutil.rmtree(restart_work, ignore_errors=True)

    # 3) Multi-viewport topbar .ui-switch DOM dimension, non-clipping, non-overlap regression
    #    and screenshots for atlas, classic, and cockpit at 1366x768, 1093x614, 911x512.
    def measure_topbar_switch(target, switch_selector, header_selector):
        return target.evaluate(
            """([swSel, hdrSel]) => {
              const sw = document.querySelector(swSel);
              const hdr = document.querySelector(hdrSel);
              if (!sw || !hdr) return { ok: false, reason: 'missing switch or header' };
              const hdrRect = hdr.getBoundingClientRect();
              const swRect = sw.getBoundingClientRect();
              const buttons = Array.from(sw.querySelectorAll('button')).map(b => {
                const r = b.getBoundingClientRect();
                return {
                  text: (b.textContent || '').trim(),
                  width: r.width,
                  height: r.height,
                  left: r.left,
                  right: r.right,
                  top: r.top,
                  bottom: r.bottom,
                  scrollWidth: b.scrollWidth,
                  clientWidth: b.clientWidth,
                  scrollHeight: b.scrollHeight,
                  clientHeight: b.clientHeight,
                };
              });
              const badge = hdr.querySelector('.badge, #badge');
              const badgeRect = badge && badge.offsetParent !== null ? badge.getBoundingClientRect() : null;
              const nav = hdr.querySelector('nav');
              const navRect = nav && nav.offsetParent !== null ? nav.getBoundingClientRect() : null;
              const overlaps = (a, b) => !(a.right <= b.left + 1 || b.right <= a.left + 1 || a.bottom <= b.top + 1 || b.bottom <= a.top + 1);
              return {
                ok: true,
                header: { left: hdrRect.left, right: hdrRect.right, width: hdrRect.width, scrollWidth: hdr.scrollWidth },
                sw: { left: swRect.left, right: swRect.right, width: swRect.width, height: swRect.height },
                buttons,
                badgeOverlap: badgeRect ? overlaps(swRect, badgeRect) : false,
                navOverlap: navRect ? overlaps(swRect, navRect) : false,
              };
            }""",
            [switch_selector, header_selector],
        )

    def reset_pref(base_url_value, ui="atlas", atlas_view="console"):
        req = urllib.request.Request(
            base_url_value + "/api/ui-preference",
            data=json.dumps({"ui": ui, "atlas_view": atlas_view}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": base_url_value},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    topbar_matrix = {}
    for vw, vh in VIEWPORTS:
        reset_pref(base_url, "atlas", "console")
        ctx = browser.new_context(viewport={"width": vw, "height": vh})
        pg = ctx.new_page()
        pg.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
        wait_boot(pg)
        wait_ui(pg, "atlas")
        atlas_m = measure_topbar_switch(pg, "#waUiSwitch", ".wa-header")
        pg.screenshot(path=str(screenshots_dir / f"unified-atlas-{vw}x{vh}.png"), full_page=False)
        pg.click('#waUiSwitch button[data-ui-choice="classic"]')
        wait_ui(pg, "classic")
        pg.wait_for_timeout(120)
        classic_m = measure_topbar_switch(pg, "#classicUiSwitch", "#classicHeader")
        pg.screenshot(path=str(screenshots_dir / f"unified-classic-{vw}x{vh}.png"), full_page=False)
        pg.click('#classicUiSwitch button[data-ui-choice="atlas"]')
        wait_ui(pg, "atlas")
        pg.click("#waCockpit")
        pg.wait_for_function("() => document.body.classList.contains('cockpit-active')", timeout=10000)
        pg.wait_for_function(
            "() => { const f=document.querySelector('#cockpitFrame'); return f && f.contentDocument && "
            "f.contentDocument.querySelector('#cockpitUiSwitch button'); }", timeout=30000,
        )
        pg.wait_for_timeout(200)
        cockpit_frame = pg.frame(url=re.compile(r"atlas-cockpit\.html"))
        cockpit_m = measure_topbar_switch(cockpit_frame, "#cockpitUiSwitch", "header")
        pg.screenshot(path=str(screenshots_dir / f"unified-cockpit-{vw}x{vh}.png"), full_page=False)
        for view_name, metric in (("atlas", atlas_m), ("classic", classic_m), ("cockpit", cockpit_m)):
            check(metric.get("ok"), f"{view_name} {vw}x{vh} topbar switch missing: {metric}")
            btns = metric["buttons"]
            check(len(btns) == 2, f"{view_name} {vw}x{vh} expected 2 switch buttons, got {len(btns)}")
            for b in btns:
                check(b["width"] >= 45 and b["height"] >= 18,
                      f"{view_name} {vw}x{vh} button '{b['text']}' squished: {b}")
                check(b["scrollWidth"] <= b["clientWidth"] + 2,
                      f"{view_name} {vw}x{vh} button '{b['text']}' text clipped: {b}")
            check(btns[0]["right"] <= btns[1]["left"] + 1,
                  f"{view_name} {vw}x{vh} switch buttons overlap: {btns}")
            check(not metric["badgeOverlap"], f"{view_name} {vw}x{vh} switch overlaps badge: {metric}")
            check(not metric["navOverlap"], f"{view_name} {vw}x{vh} switch overlaps nav: {metric}")
            check(metric["sw"]["right"] <= metric["header"]["right"] + 2,
                  f"{view_name} {vw}x{vh} switch overflows header: {metric}")
        topbar_matrix[f"{vw}x{vh}"] = {"atlas": atlas_m, "classic": classic_m, "cockpit": cockpit_m}
        ctx.close()
    result["topbar_switch_matrix"] = topbar_matrix

    # 4) Delayed-response rapid switching race test: first POST delayed 450ms in-page
    #    (non-blocking), firing all 4 clicks synchronously to test serialization & latest-wins.
    reset_pref(base_url, "atlas", "console")
    race_ctx = browser.new_context(viewport={"width": 1366, "height": 768})
    race_pg = race_ctx.new_page()
    race_pg.goto(base_url + "/atlas.html", wait_until="domcontentloaded")
    wait_boot(race_pg)
    wait_ui(race_pg, "atlas")
    race_result = race_pg.evaluate(
        """async () => {
          const origFetch = window.fetch.bind(window);
          const sent = [];
          let cur = 0, maxCur = 0;
          window.fetch = async (url, init = {}) => {
            if (String(url).includes('/api/ui-preference') && String(init.method || 'GET').toUpperCase() === 'POST') {
              const idx = sent.length;
              sent.push(JSON.parse(init.body || '{}'));
              cur += 1;
              if (cur > maxCur) maxCur = cur;
              if (idx === 0) await new Promise(r => setTimeout(r, 450));
              try {
                return await origFetch(url, init);
              } finally {
                cur -= 1;
              }
            }
            return origFetch(url, init);
          };
          document.querySelector('#waUiSwitch button[data-ui-choice="classic"]').click();
          document.querySelector('#classicUiSwitch button[data-ui-choice="atlas"]').click();
          document.querySelector('#waUiSwitch button[data-ui-choice="classic"]').click();
          document.querySelector('#classicUiSwitch button[data-ui-choice="atlas"]').click();
          await new Promise(r => setTimeout(r, 900));
          window.fetch = origFetch;
          return { maxConcurrent: maxCur, sent };
        }"""
    )
    final_pref = wait_pref(base_url, "atlas", "console")
    check(race_result["maxConcurrent"] == 1,
          f"ui-preference POSTs overlapped (max concurrent {race_result['maxConcurrent']})")
    check(race_result["sent"] and race_result["sent"][-1] == {"ui": "atlas", "atlas_view": "console"},
          f"delayed rapid switch did not end with atlas/console: {race_result['sent']}")
    result["preference_race"] = {
        "max_concurrent": race_result["maxConcurrent"],
        "sequence_sent": race_result["sent"],
        "final_persisted": final_pref,
    }
    race_ctx.close()

    report["unified_client"] = result


def stop_server(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--screenshots", type=Path, default=DEFAULT_SCREENSHOTS)
    parser.add_argument("--candidate-models-dir", type=Path, default=DEFAULT_CANDIDATE_MODELS)
    parser.add_argument("--chrome", default=DEFAULT_CHROME)
    args = parser.parse_args()
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright is required: uv run --offline --with playwright python scripts/verify_winddesk_webstyle.py", file=sys.stderr)
        return 2
    candidate = args.candidate.resolve()
    if not (candidate / "web/atlas.html").is_file():
        print(f"candidate atlas.html not found: {candidate}", file=sys.stderr)
        return 2
    candidate_models = args.candidate_models_dir.resolve()
    if not candidate_models.is_dir():
        print(f"candidate models dir not found: {candidate_models}", file=sys.stderr)
        return 2
    work = Path(tempfile.mkdtemp(prefix="winddesk-webstyle-verify-"))
    old_db_files = {
        "WindDesk": work / "localappdata" / "WindDesk" / "workspace.sqlite3",
        "WindDesk-History-1.5": work / "localappdata" / "WindDesk-History-1.5" / "workspace.sqlite3",
    }
    for path in old_db_files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"OLD-WINDDESK-DB-SENTINEL:" + path.parent.name.encode())
    old_db_hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                     for name, path in old_db_files.items()}
    args.screenshots.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "candidate": str(candidate),
        "platform": "Linux Chromium/Playwright equivalent; not Windows native",
        "viewports": {}, "downloads": [], "operations": {},
    }
    proc = None
    try:
        proc, base_url, ready = start_server(candidate, work)
        report["server_ready_ms"] = round(ready * 1000, 2)
        workspace = http_json(base_url + "/api/workspace")
        report["workspace_demo"] = bool(workspace.get("demo"))
        report["workspace_station_masked"] = workspace.get("station") != "示范风电场"
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, executable_path=args.chrome)
            try:
                for vw, vh in VIEWPORTS:
                    audit_viewport(browser, base_url, workspace, vw, vh, args.screenshots, report)
                race_suite(browser, base_url, workspace, report)
                original_style_suite(browser, base_url, workspace, report)
                model_management_suite(browser, base_url, candidate_models, report)
                cockpit_suite(browser, base_url, workspace, report)
                constant_power_suite(browser, base_url, workspace, report)
                unified_client_suite(browser, base_url, workspace, candidate, report, args.screenshots)
                functional_suite(browser, base_url, workspace, proc, work, report)
            finally:
                browser.close()
        for name, path in old_db_files.items():
            check(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == old_db_hashes[name],
                  f"old {name} database was modified")
            check([p.name for p in path.parent.iterdir()] == ["workspace.sqlite3"],
                  f"old {name} database directory gained files")
        new_db = work / "localappdata" / "WindDesk-Atlas-History" / "workspace.sqlite3"
        check(new_db.is_file(), "new WindDesk-Atlas-History database not created in isolated path")
        report["database_isolation"] = {
            "old_databases_untouched": sorted(old_db_files),
            "old_db_sha256": old_db_hashes,
            "new_demo_db": str(new_db.relative_to(work)),
        }
        report["passed"] = True
        print(json.dumps({
            "passed": True,
            "server_ready_ms": report["server_ready_ms"],
            "viewports": list(report["viewports"]),
            "downloads": len(report["downloads"]),
            "operations": sorted(report["operations"]),
            "race_regressions": sorted(report["race_regressions"]),
            "model_management": {"builtin": 6, "candidate": 4, "defaults_restored": True},
            "cockpit_view": {
                "V7_fixed": report["cockpit_view"]["V7_fixed"],
                "V7_simulated_live": report["cockpit_view"]["V7_simulated_live"]["live_steps"],
                "V38_day_ahead": report["cockpit_view"]["V38_day_ahead"]["sub"],
                "V33_medium_term": report["cockpit_view"]["V33_medium_term"],
                "task_isolation": report["cockpit_view"]["task_isolation"]["day_panel_clean"],
                "replay_heatmap_cells": report["cockpit_view"]["replay_day_ahead"]["heat_cells"],
                "responsive": sorted(report["cockpit_view"]["responsive"]),
            },
            "database_isolation": report["database_isolation"],
            "constant_power_energy": {
                "webstyle": report["constant_power_energy"]["webstyle"],
                "originalstyle": report["constant_power_energy"]["originalstyle"],
                "cockpit": report["constant_power_energy"]["cockpit"],
            },
            "champion": {k: {"max_abs_diff_kw": v["max_abs_diff_kw"], "energy_mwh": v["energy_mwh"]}
                         for k, v in report["operations"]["champion"].items()},
            "cockpit_energy": {
                "V7_fixed": report["cockpit_view"]["V7_fixed"]["energy_mwh"],
                "V7_simulated_live": report["cockpit_view"]["V7_simulated_live"]["energy_mwh"],
                "V38_day_ahead": report["cockpit_view"]["V38_day_ahead"]["energy_mwh"],
                "V33_medium_term": report["cockpit_view"]["V33_medium_term"]["energy_mwh"],
            },
            "unified_client": report["unified_client"],
            "output": str(args.output),
        }, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        report["passed"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"VERIFY_FAILED: {report['error']}", file=sys.stderr)
        return 1
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
