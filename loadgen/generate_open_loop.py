import asyncio
import aiohttp
import csv
import os
import time
import numpy as np
from datetime import datetime, timezone

URL = "http://localhost:8080/?n=18000"
HOST_HEADER = "fn-cpu-heavy.default.127.0.0.1.sslip.io"
OUT_FILE = "data/open_loop_telemetry.csv"

# (phase_name, duration_sec, rps)
# Includes an idle_gap (0 RPS) to force scale-to-zero / cold starts
PHASES = [
    ("steady_low", 40, 4.0),
    ("gradual_ramp", 50, None),   # ramps 4 -> 22 RPS
    ("sudden_spike", 40, 28.0),
    ("idle_gap", 70, 0.0),        # triggers Knative scale-to-zero
    ("post_idle_burst", 40, 18.0),
]

in_flight = 0
results = []

async def fire_request(session, req_id, phase, scheduled_ts, inter_arrival_ms):
    global in_flight
    in_flight += 1
    conc_at_send = in_flight
    t0 = time.perf_counter()
    status = 0
    exec_ms = 0.0
    envoy_ms = 0.0
    cold = False

    try:
        async with session.get(URL, headers={"Host": HOST_HEADER}, timeout=aiohttp.ClientTimeout(total=30)) as resp:
            status = resp.status
            envoy_ms = float(resp.headers.get("x-envoy-upstream-service-time", 0.0))
            cold = resp.headers.get("x-cold-start", "false").lower() == "true"
            if status == 200:
                data = await resp.json()
                exec_ms = float(data.get("exec_ms", 0.0))
    except Exception:
        status = -1
    finally:
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        in_flight -= 1

    results.append({
        "req_id": req_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "epoch_s": round(scheduled_ts, 4),
        "phase": phase,
        "status_code": status,
        "inter_arrival_ms": round(inter_arrival_ms, 2),
        "concurrency": conc_at_send,
        "e2e_ms": round(e2e_ms, 2),
        "exec_ms": round(exec_ms, 2),
        "envoy_ms": round(envoy_ms, 2),
        "cold_start": cold,
    })

async def main():
    os.makedirs("data", exist_ok=True)
    rng = np.random.default_rng(42)
    req_id = 0
    tasks = []

    connector = aiohttp.TCPConnector(limit=100)
    async with aiohttp.ClientSession(connector=connector) as session:
        for phase, duration, rps in PHASES:
            print(f"Starting phase: {phase} ({duration}s)")
            if rps == 0.0:
                await asyncio.sleep(duration)
                continue

            phase_start = time.perf_counter()
            while (time.perf_counter() - phase_start) < duration:
                elapsed = time.perf_counter() - phase_start
                curr_rps = (4.0 + (18.0 * (elapsed / duration))) if rps is None else rps
                gap_s = rng.exponential(1.0 / curr_rps)
                await asyncio.sleep(gap_s)

                req_id += 1
                tasks.append(asyncio.create_task(
                    fire_request(session, req_id, phase, time.time(), gap_s * 1000.0)
                ))

        print("Waiting for in-flight requests to complete...")
        await asyncio.gather(*tasks)

    results.sort(key=lambda r: r["req_id"])
    fieldnames = list(results[0].keys())
    with open(OUT_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    ok = sum(1 for r in results if r["status_code"] == 200)
    colds = sum(1 for r in results if r["cold_start"])
    print(f"Done: {len(results)} requests | 200 OK: {ok} | Cold starts: {colds} | Saved to {OUT_FILE}")

if __name__ == "__main__":
    asyncio.run(main())
