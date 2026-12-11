"""Замена YOLO_CR.predict на onnxruntime (DirectML для AMD, иначе CUDA/CPU)."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

from katacr.yolov8.custom_utils import non_max_suppression


def _providers():
    available = ort.get_available_providers()
    order = ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    return [p for p in order if p in available]


class OnnxYOLO:
    def __init__(self, onnx_path, iou=0.7, max_det=300):
        onnx_path = Path(onnx_path)
        self.names = {
            int(k): v
            for k, v in json.loads(
                onnx_path.with_suffix(".names.json").read_text(encoding="utf-8")
            ).items()
        }
        options = ort.SessionOptions()
        options.enable_mem_pattern = False  # требуется для DirectML
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(onnx_path), options, providers=_providers()
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.imgsz = tuple(inp.shape[2:])  # (H, W)
        self.letterbox = LetterBox(self.imgsz, auto=False, stride=32)
        self.iou, self.max_det = iou, max_det

    def predict(self, x, verbose=False, conf=0.25):
        """x: BGR-изображение (H, W, 3). Возвращает список из одного результата."""
        img = self.letterbox(image=x)
        blob = np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1))[None]
        blob = blob.astype(np.float32) / 255.0
        out = self.session.run(None, {self.input_name: blob})[0]
        pred = non_max_suppression(
            torch.from_numpy(out), conf, self.iou, max_det=self.max_det
        )[0]
        pred[:, :4] = ops.scale_boxes(self.imgsz, pred[:, :4], x.shape)
        return [SimpleNamespace(orig_boxes=pred, names=self.names)]
