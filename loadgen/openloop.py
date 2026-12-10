import argparse
import asyncio
import csv
import json
import platform
import random
import sys
import time
from pathlib import Path
import httpx

async def send_one(client, url, headers, req_id, phase_name, scenario_name, run_id, results):
    sent_ts = time.time()
    t0 = time.perf_counter()
    status = 0
    cold = ""
    exec_ms = ""
    pod = ""
    try:
        resp = await client.get(url, headers=headers)
        status = resp.status_code
        cold = resp.headers.get("X-Cold-Start", "")
        if status == 200:
            data = resp.json()
            exec_ms = data.get("exec_ms", "")
            pod = data.get("pod", "")
            if not cold and "cold" in data:
                cold = str(data["cold"]).lower()
    except Exception:
        status = 0
    e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    results.append({
        "run_id": run_id,
        "scenario": scenario_name,
        "phase": phase_name,
        "req_id": req_id,
        "sent_ts": sent_ts,
        "e2e_ms": e2e_ms,
        "status": status,
        "cold": cold,
        "exec_ms": exec_ms,
        "pod": pod,
    })

async def run_load(args):
    with open(args.scenario) as f:
        sc = json.load(f)

    scenario_name = sc.get("name", Path(args.scenario).stem)
    phases = sc["phases"]
    rng = random.Random(args.seed)

    # Precompute Poisson arrivals per phase
    schedule = []
    offset = 0.0
    phase_offsets = []
    for ph in phases:
        dur = float(ph["duration_s"])
        rate = float(ph["rate_rps"])
        p_start = offset
        p_end = offset + dur
        phase_offsets.append((ph["name"], p_start, p_end, rate))
        if rate > 0:
            t = p_start
            while True:
                t += rng.expovariate(rate)
                if t >= p_end:
                    break
                schedule.append((t, ph["name"]))
        offset = p_end

    url = args.url
    if args.reps is not None:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}reps={args.reps}"
    headers = {"Host": args.host_header} if args.host_header else {}

    out_dir = Path(args.outdir) / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    tasks = []
    limits = httpx.Limits(max_connections=500, max_keepalive_connections=100)
    async with httpx.AsyncClient(limits=limits, timeout=30.0) as client:
        t_run_start = time.perf_counter()
        epoch_start = time.time()

        for req_id, (arr_offset, ph_name) in enumerate(schedule):
            target_t = t_run_start + arr_offset
            now = time.perf_counter()
            if target_t > now:
                await asyncio.sleep(target_t - now)
            tasks.append(asyncio.create_task(
                send_one(client, url, headers, req_id, ph_name, scenario_name, args.run_id, results)
            ))

        if tasks:
            await asyncio.wait(tasks, timeout=30.0)

    # Save requests.csv
    results.sort(key=lambda r: r["req_id"])
    cols = ["run_id", "scenario", "phase", "req_id", "sent_ts", "e2e_ms", "status", "cold", "exec_ms", "pod"]
    with open(out_dir / "requests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(results)

    # Save changes.json
    changes = [
        {"phase": name, "start_ts": epoch_start + s, "end_ts": epoch_start + e, "rate_rps": r}
        for name, s, e, r in phase_offsets
    ]
    with open(out_dir / "changes.json", "w") as f:
        json.dump(changes, f, indent=2)

    # Save env.txt
    with open(out_dir / "env.txt", "w") as f:
        f.write(f"cmd: {' '.join(sys.argv)}\n")
        f.write(f"python: {platform.python_version()}\n")
        f.write(f"platform: {platform.platform()}\n")
        f.write(f"seed: {args.seed}\n")

    ok = [r["e2e_ms"] for r in results if r["status"] == 200]
    print(f"Done: {len(results)} sent | 200 OK: {len(ok)} | Errors: {len(results) - len(ok)} | Saved to {out_dir}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--outdir", default="data/raw")
    parser.add_argument("--host-header", default=None)
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(run_load(args))

if __name__ == "__main__":
    main()
