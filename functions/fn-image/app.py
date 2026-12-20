import io, os, threading, time
from flask import Flask, jsonify, make_response, request
from PIL import Image

app = Flask(__name__)
_cold_lock = threading.Lock()
_is_cold = True

@app.route("/healthz")
def healthz():
    return "ok", 200

@app.route("/")
def handle():
    global _is_cold
    try:
        reps = min(max(int(request.args.get("reps", 1)), 1), 20)
    except (ValueError, TypeError):
        return jsonify({"error": "invalid reps parameter"}), 400

    with _cold_lock:
        cold = _is_cold
        _is_cold = False

    t0 = time.perf_counter()
    for _ in range(reps):
        with Image.open("sample.jpg") as img:
            for w in (320, 640, 1280):
                h = int(img.height * (w / img.width))
                resized = img.resize((w, h), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                resized.save(buf, format="JPEG")
    exec_ms = (time.perf_counter() - t0) * 1000.0

    resp = make_response(jsonify({
        "exec_ms": round(exec_ms, 2),
        "cold": cold,
        "pod": os.environ.get("HOSTNAME", "unknown"),
        "reps": reps
    }))
    resp.headers["X-Cold-Start"] = "true" if cold else "false"
    return resp
