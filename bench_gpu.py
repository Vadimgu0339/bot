"""Сравнение скорости одной модели бота на процессоре и RX 580 (DirectML).

Положить в корень проекта.
  python bench_gpu.py export   - в окружении бота, создаёт ONNX-файл
  python bench_gpu.py bench    - в отдельном окружении с onnxruntime-directml
"""
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PT = ROOT / "katacr_detection/katacr_detection/models/detector1_v0.7.13.pt"
ONNX = ROOT / "bench_detector1.onnx"


def export():
    sys.path.insert(0, str(ROOT))
    from katacr.yolov8.train import YOLO_CR

    model = YOLO_CR(str(PT))
    out = model.export(format="onnx", imgsz=model.model.args.get("imgsz", 896), opset=12)
    shutil.move(out, ONNX)
    print("Готово:", ONNX)


def bench():
    import numpy as np
    import onnxruntime as ort

    available = ort.get_available_providers()
    if "DmlExecutionProvider" not in available:
        sys.exit(f"DirectML не найден, доступно только: {available}")

    results = {}
    for name, provider in [("Процессор", "CPUExecutionProvider"),
                           ("RX 580", "DmlExecutionProvider")]:
        options = ort.SessionOptions()
        if provider == "DmlExecutionProvider":
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(str(ONNX), options, providers=[provider])
        inp = session.get_inputs()[0]
        x = np.random.default_rng(0).random(inp.shape, dtype=np.float32)
        feed = {inp.name: x}
        for _ in range(3):  # прогрев
            session.run(None, feed)
        times = []
        for _ in range(30):
            start = time.perf_counter()
            session.run(None, feed)
            times.append(time.perf_counter() - start)
        results[name] = float(np.median(times))
        print(f"{name}: {results[name] * 1000:.0f} мс на кадр (вход {inp.shape})")

    print(f"Ускорение на видеокарте: в {results['Процессор'] / results['RX 580']:.2f} раза")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    {"export": export, "bench": bench}.get(mode, lambda: print(__doc__))()
