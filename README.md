# CPU-Benchmark-Study
Code and results for the paper on post-training INT8 quantization of lightweight crop-disease classifiers (PlantVillage, gray-level).

- run_pipeline.py: split, train, evaluate, quantize (PyTorch FX), export and quantize (ONNX Runtime)
- bench.py: ONNX Runtime CPU benchmark
- split.json: the leakage-aware train/val/test split
- fp32_*.json, q_*.json: FP32 and PyTorch FX INT8 results per model and seed
- efficientnet_b0.json, mobilenetv3_large_100.json, mobilevit_s.json: ONNX Runtime INT8 results with percentile calibration (Table VI)
- results.json: aggregated results; its "ort" entry holds the default-calibration ONNX results (the default entropy calibrator reduced to min-max, see Section V-E)
- bench_google_colab_cpu.jsonl, bench_colab_percentile.jsonl: benchmark sessions 1 and 2
