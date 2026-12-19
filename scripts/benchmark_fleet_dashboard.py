# /// script
# requires-python = ">=3.13"
# dependencies = ["httpx[http2]", "playwright"]
# ///
"""Bounded, read-only HTTPS replay benchmarks. Run each profile separately."""
import argparse
import asyncio
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import httpx
from playwright.sync_api import sync_playwright

URL = "https://49.233.91.122/windpower/"
FILES = ["", "app.js", "screen.css", "data.json", "day.json"]
PROFILES = {"weak": (200, 125000, 50000), "slow": (450, 32000, 16000)}


async def load(password, legacy):
    resources = FILES + (["ultra.json", "medium.json", "units.json"] if legacy else
                         ["ultra-60.json", "medium-7.json", "units-index.json"])
    for concurrency in (1, 4, 8):
        async with httpx.AsyncClient(base_url=URL, http2=True, timeout=10, trust_env=False,
                                     auth=("wind", password), headers={"Accept-Encoding": "gzip"}) as client:
            (await client.get("data.json")).raise_for_status()

            async def worker(offset):
                samples = []
                for index in range(offset, 32, concurrency):
                    name = resources[index % len(resources)]
                    start = perf_counter()
                    response = await client.get(name)
                    response.raise_for_status()
                    if name.endswith("json") and not response.json():
                        raise ValueError(name)
                    samples.append((perf_counter() - start, response.num_bytes_downloaded))
                return samples

            start = perf_counter()
            batches = await asyncio.gather(*(worker(j) for j in range(concurrency)))
            elapsed = perf_counter() - start
            samples = [row for batch in batches for row in batch]
            times = sorted(round(t * 1000) for t, _ in samples)
            print(dict(concurrency=concurrency, requests=len(times), rps=round(len(times)/elapsed, 2),
                       median_ms=median(times), p95_ms=times[math.ceil(len(times)*.95)-1],
                       max_ms=times[-1], bytes=sum(size for _, size in samples)), flush=True)
            if times[-1] >= 9000:
                raise TimeoutError("Stop before increasing concurrency")
        await asyncio.sleep(1)


def browser(password, profile):
    latency, down, up = PROFILES[profile]
    actions = [(None, ".confidence"), ("#past", "#task"), ("#task [value=ultra]", "#lead"),
               ("#task [value=medium]", '#days [value="7"]'), ("#operations", ".unitList")]
    with sync_playwright() as p:
        chrome = p.chromium.launch(channel="chrome")
        for run in range(3 if profile == "weak" else 1):
            page = chrome.new_page(http_credentials={"username": "wind", "password": password})
            page.set_default_timeout(50000)
            session = page.context.new_cdp_session(page)
            session.send("Network.enable")
            session.send("Network.emulateNetworkConditions", dict(
                offline=False, latency=latency, downloadThroughput=down, uploadThroughput=up))
            for action, selector in actions:
                start = perf_counter()
                if action:
                    page.click(action)
                else:
                    page.goto(URL)
                page.wait_for_selector(selector)
                print(run, selector, round(perf_counter()-start, 3), flush=True)
            page.close()
        chrome.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["legacy", "load", *PROFILES])
    profile = parser.parse_args().profile
    password = (Path.home()/".config/windpower/dashboard-password.txt").read_text().strip()
    if profile in PROFILES:
        browser(password, profile)
    else:
        asyncio.run(load(password, profile == "legacy"))
