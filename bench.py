#!/usr/bin/env python3
"""Latency / memory benchmark for the ONNX models written by `run_pipeline.py export`.

Protocol: batch 1, 3x224x224 float32 input, CPU execution provider, N warm-up runs
(not timed) followed by N timed runs. Each model is measured in its own process so the
peak-memory figure belongs to that model alone.

Usage (Colab or Termux), from the folder that holds the *.onnx files:
    python bench.py --onnx-dir onnx --device "Galaxy S21 FE (Exynos 2100)" --threads 4
Writes bench_<tag>.jsonl next to the script (one JSON line per model/precision).
Copy that file into your --out folder and re-run `aggregate`.
"""
import argparse, json, os, resource, subprocess, sys, time

MODELS = ["mobilenetv3_large_100", "efficientnet_b0", "mobilevit_s"]
PRECISIONS = ["fp32", "int8"]


def run_one(path, threads, n, warmup):
    import numpy as np
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    x = np.random.RandomState(0).randn(1, 3, 224, 224).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        t.append((time.perf_counter() - t0) * 1000.0)
    t = np.array(t)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KB -> MB (Linux/Android)
    return {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
            "mean_ms": float(t.mean()), "peak_rss_mb": float(rss_mb)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", default="onnx")
    ap.add_argument("--device", required=False, default="unknown device")
    ap.add_argument("--tag", default=None, help="short name used in the output file name")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)  # internal: measure a single file
    a = ap.parse_args()

    if a.one:                                    # child process: print one JSON line and exit
        print(json.dumps(run_one(a.one, a.threads, a.n, a.warmup)))
        return

    tag = a.tag or "".join(c if c.isalnum() else "_" for c in a.device).strip("_").lower()
    out = f"bench_{tag}.jsonl"
    import onnxruntime as ort
    for name in MODELS:
        for prec in PRECISIONS:
            path = os.path.join(a.onnx_dir, f"{name}_{prec}.onnx")
            if not os.path.exists(path):
                print("missing", path); continue
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", path, "--threads", str(a.threads),
                                "--n", str(a.n), "--warmup", str(a.warmup)], capture_output=True, text=True)
            lines = [l for l in r.stdout.strip().splitlines() if l.startswith("{")]
            if r.returncode != 0 or not lines:
                print("FAILED", path, r.stderr[-500:]); continue
            rec = json.loads(lines[-1])
            rec.update(device=a.device, model=name, precision=prec, threads=a.threads, n=a.n, warmup=a.warmup,
                       batch=1, input="1x3x224x224", provider="CPUExecutionProvider", onnxruntime=ort.__version__,
                       size_mb=os.path.getsize(path) / 1e6)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{name:24s} {prec}  median {rec['median_ms']:.2f} ms  p95 {rec['p95_ms']:.2f} ms  "
                  f"peak RSS {rec['peak_rss_mb']:.0f} MB")
    print("wrote", out)


if __name__ == "__main__":
    main()
