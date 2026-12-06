import time
import os
import tempfile
from flask import Flask, request, jsonify, make_response

app = Flask(__name__)
is_cold_start = True

@app.route("/", methods=["GET"])
def handle():
    global is_cold_start
    cold = is_cold_start
    is_cold_start = False

    kb = int(request.args.get("kb", 512))
    delay_ms = float(request.args.get("delay_ms", 20))
    start = time.perf_counter()

    # Simulate file write/read + network wait
    with tempfile.NamedTemporaryFile(delete=True) as tmp:
        tmp.write(os.urandom(kb * 1024))
        tmp.flush()
        tmp.seek(0)
        _ = tmp.read()
    time.sleep(delay_ms / 1000.0)

    exec_ms = (time.perf_counter() - start) * 1000
    resp = make_response(jsonify({
        "status": "ok",
        "workload": "io-oriented",
        "bytes_processed": kb * 1024,
        "exec_ms": round(exec_ms, 2)
    }))
    resp.headers["X-Cold-Start"] = str(cold).lower()
    return resp

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
