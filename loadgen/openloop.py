import argparse, json, os, random, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import requests

parser = argparse.ArgumentParser()
parser.add_argument("--url", required=True)
parser.add_argument("--scenario", required=True)
parser.add_argument("--run-id", required=True)
args = parser.parse_args()

with open(args.scenario) as f:
    sc = json.load(f)

out_dir = os.path.join("data", "raw", args.run_id)
os.makedirs(out_dir, exist_ok=True)

session = requests.Session()
adapter = requests.adapters.HTTPAdapter(pool_connections=100, pool_maxsize=100)
session.mount("http://", adapter)

def send_req(url, sent_ts, phase, scenario_name):
    t0 = time.perf_counter()
    try:
        r = session.get(url, timeout=30)
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        data = r.json() if r.status_code == 200 else {}
        return {
            "sent_ts": sent_ts,
            "status": r.status_code,
            "e2e_ms": round(e2e_ms, 2),
            "exec_ms": data.get("exec_ms", None),
            "cold": data.get("cold", False),
            "pod": data.get("pod", None),
            "phase": phase,
            "scenario": scenario_name,
            "run_id": args.run_id,
        }
    except Exception:
        return {
            "sent_ts": sent_ts,
            "status": 500,
            "e2e_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "exec_ms": None,
            "cold": False,
            "pod": None,
            "phase": phase,
            "scenario": scenario_name,
            "run_id": args.run_id,
        }

futures = []
changes = []

with ThreadPoolExecutor(max_workers=64) as pool:
    for p in sc["phases"]:
        name = p["name"]
        dur = p["duration_s"]
        rate = p["rate_rps"]
        start_ts = time.time()
        print(f"Phase: {name} | rate={rate} rps | duration={dur}s")

        if rate <= 0:
            time.sleep(dur)
            end_ts = time.time()
        else:
            next_t = time.perf_counter()
            phase_end = next_t + dur
            while time.perf_counter() < phase_end:
                now = time.perf_counter()
                if now < next_t:
                    time.sleep(next_t - now)
                futures.append(pool.submit(send_req, args.url, time.time(), name, sc["name"]))
                next_t += random.expovariate(rate)
            end_ts = time.time()

        changes.append({
            "phase": name,
            "rate_rps": rate,
            "start_ts": start_ts,
            "end_ts": end_ts,
        })

    print("Waiting for in-flight requests...")
    rows = [fut.result() for fut in as_completed(futures)]

df = pd.DataFrame(rows).sort_values("sent_ts").reset_index(drop=True)
df.to_csv(os.path.join(out_dir, "requests.csv"), index=False)
with open(os.path.join(out_dir, "changes.json"), "w") as f:
    json.dump(changes, f, indent=2)

ok = (df["status"] == 200).sum()
print(f"Done: {len(df)} requests | 200 OK: {ok} | Saved to {out_dir}")
