import argparse, json, os

parser = argparse.ArgumentParser()
parser.add_argument("--capacity", type=float, required=True, help="Capacity C in rps")
args = parser.parse_args()
C = args.capacity

os.makedirs("scenarios", exist_ok=True)

scenarios = {
    "steady": {
        "name": "steady",
        "phases": [{"name": "steady_0.5C", "duration_s": 1200, "rate_rps": round(0.5 * C, 3)}]
    },
    "spike": {
        "name": "spike",
        "phases": [
            {"name": "base_1", "duration_s": 400, "rate_rps": round(0.5 * C, 3)},
            {"name": "spike_1", "duration_s": 120, "rate_rps": round(1.2 * C, 3)},
            {"name": "base_2", "duration_s": 400, "rate_rps": round(0.5 * C, 3)},
            {"name": "spike_2", "duration_s": 120, "rate_rps": round(1.2 * C, 3)},
            {"name": "base_3", "duration_s": 400, "rate_rps": round(0.5 * C, 3)},
        ]
    },
    "ramp": {
        "name": "ramp",
        "phases": [{"name": "ramp_start", "duration_s": 300, "rate_rps": round(0.3 * C, 3)}] +
                  [{"name": f"ramp_step_{i+1}", "duration_s": 30, "rate_rps": round((0.3 + (0.8 * (i + 1) / 16)) * C, 3)} for i in range(16)] +
                  [{"name": "ramp_peak", "duration_s": 120, "rate_rps": round(1.1 * C, 3)}]
    },
    "bursty": {
        "name": "bursty",
        "phases": [
            p for i in range(15) for p in (
                {"name": f"low_{i+1}", "duration_s": 40, "rate_rps": round(0.25 * C, 3)},
                {"name": f"burst_{i+1}", "duration_s": 20, "rate_rps": round(1.0 * C, 3)}
            )
        ]
    },
    "sparse": {
        "name": "sparse",
        "phases": [
            p for i in range(6) for p in (
                {"name": f"silence_{i+1}", "duration_s": 150, "rate_rps": 0},
                {"name": f"active_{i+1}", "duration_s": 60, "rate_rps": round(0.5 * C, 3)}
            )
        ]
    }
}

for name, data in scenarios.items():
    with open(f"scenarios/{name}.json", "w") as f:
        json.dump(data, f, indent=2)
    total_s = sum(p["duration_s"] for p in data["phases"])
    print(f"Wrote scenarios/{name}.json (total {total_s/60:.1f} min)")
