import os, re, threading, time
from collections import Counter
from flask import Flask, jsonify, make_response, request

app = Flask(__name__)
_cold_lock = threading.Lock()
_is_cold = True

@app.route("/healthz")
def healthz():
    return "ok", 200

@app.route("/")
def handle():
    global _is_cold
    with _cold_lock:
        cold = _is_cold
        _is_cold = False

    reps = min(max(int(request.args.get("reps", 1)), 1), 20)
    t0 = time.perf_counter()
    top_words = []
    for _ in range(reps):
        with open("sample.txt", "r", encoding="utf-8", errors="ignore") as f:
            words = re.findall(r"[a-z]+", f.read().lower())
            top_words = Counter(words).most_common(10)
    exec_ms = (time.perf_counter() - t0) * 1000.0

    resp = make_response(jsonify({
        "exec_ms": round(exec_ms, 2),
        "cold": cold,
        "pod": os.environ.get("HOSTNAME", "unknown"),
        "reps": reps,
        "top_words": top_words
    }))
    resp.headers["X-Cold-Start"] = "true" if cold else "false"
    return resp
