"""Экспорт обеих моделей KataCR в ONNX (запускать в окружении бота из корня проекта):
    python export_onnx.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from katacr.yolov8.train import YOLO_CR  # noqa: E402

MODELS = ROOT / "katacr_detection/katacr_detection/models"
IMGSZ = 896

for name in ("detector1_v0.7.13", "detector2_v0.7.13"):
    model = YOLO_CR(str(MODELS / f"{name}.pt"))
    names = {int(k): v for k, v in model.names.items()}
    out = model.export(format="onnx", imgsz=IMGSZ, opset=12)
    assert Path(out) == MODELS / f"{name}.onnx", out
    (MODELS / f"{name}.names.json").write_text(json.dumps(names), encoding="utf-8")
    print("Готово:", out)
