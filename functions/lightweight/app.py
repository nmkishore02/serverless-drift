import time
from flask import Flask, request, make_response, jsonify

app = Flask(__name__)
is_warm = False

@app.route("/", methods=["GET", "POST"])
def handle():
    global is_warm
    start = time.perf_counter()
    cold_start = not is_warm
    is_warm = True

    # Simulate lightweight work (or pass ?ms=50 to test)
    delay_ms = int(request.args.get("ms", 10))
    time.sleep(delay_ms / 1000.0)

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    resp = make_response(jsonify({
        "status": "ok",
        "cold_start": cold_start,
        "exec_ms": round(elapsed_ms, 2)
    }))
    resp.headers["X-Cold-Start"] = str(cold_start).lower()
    return resp

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
