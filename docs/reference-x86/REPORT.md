Environment: x86_64, unlimited

| Model | Runtime | Size (MB) | Input | Inference (ms) | p95 (ms) | End-to-end FPS | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|
| yolo11n_320_int8.tflite | tflite | 3.2 | 320 | 3.8 | 4.5 | 209.9 | 0.364 |
| yolo11n_320_fp32.tflite | tflite | 10.7 | 320 | 7.9 | 9.8 | 111.0 | 0.371 |
| yolo11n_320_int8.onnx | onnxruntime | 3.1 | 320 | 9.3 | 11.3 | 92.2 | 0.368 |
| yolo11n_320_fp32.onnx | onnxruntime | 10.6 | 320 | 10.6 | 12.1 | 82.6 | 0.371 |
| yolo11n_640_int8.onnx | onnxruntime | 3.3 | 640 | 27.5 | 30.9 | 31.5 | 0.463 |
| yolo11n_640_fp32.onnx | onnxruntime | 10.7 | 640 | 30.8 | 38.9 | 28.1 | 0.495 |
