import time
import math
from flask import Flask, request, jsonify, make_response

app = Flask(__name__)
is_cold_start = True

def compute_primes(n):
    count = 0
    for num in range(2, n):
        if all(num % i != 0 for i in range(2, int(math.sqrt(num)) + 1)):
            count += 1
    return count

@app.route("/", methods=["GET"])
def handle():
    global is_cold_start
    cold = is_cold_start
    is_cold_start = False

    n = int(request.args.get("n", 15000))
    start = time.perf_counter()
    primes = compute_primes(n)
    exec_ms = (time.perf_counter() - start) * 1000

    resp = make_response(jsonify({
        "status": "ok",
        "workload": "cpu-heavy",
        "primes_found": primes,
        "exec_ms": round(exec_ms, 2)
    }))
    resp.headers["X-Cold-Start"] = str(cold).lower()
    return resp

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
