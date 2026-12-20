from ultralytics.cfg import get_cfg
from katacr.yolov8.train import YOLO_CR

cfg = dict(get_cfg("katacr/yolov8/ClashRoyale.yaml"))
cfg.update(
    data=r"C:\Users\vadim\Desktop\bot\ClashRoyaleBuildABot_x_KataCR\katacr\yolov8\data_test.yaml",
    epochs=30,
    patience=8,
    batch=1,
    imgsz=896,
    workers=0,
    device="cpu",
    project="finetune_smoke",
    name="detector1_100_images",
    exist_ok=False,
    pretrained=False,
)

model = YOLO_CR(
    r"katacr_detection\katacr_detection\models\best.pt"
)
model.train(**cfg)