import json
from pathlib import Path

from katacr.yolov8.train import YOLO_CR

best = Path(r"finetune_smoke\detector1_100_images7\weights\best.pt")
model = YOLO_CR(str(best))

onnx_path = Path(model.export(format="onnx", imgsz=896, opset=12))
names = {int(k): v for k, v in model.names.items()}
onnx_path.with_suffix(".names.json").write_text(
    json.dumps(names),
    encoding="utf-8",
)

print("ONNX:", onnx_path)
print("Names:", onnx_path.with_suffix(".names.json"))