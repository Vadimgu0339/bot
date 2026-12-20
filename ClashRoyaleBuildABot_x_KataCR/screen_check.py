import sys
import numpy as np
from PIL import Image

SCREENS = {
    "lobby": (424, 126, 506, 181),
    "in_game": (148, 1254, 163, 1274),
    "end_of_game": (380, 1121, 565, 1194),
}
REF_DIR = "clashroyalebuildabot/images/screen"

def h(img):
    return np.array(img.resize((8, 8), Image.Resampling.BILINEAR),
                    dtype=np.float32).flatten()

# бот всегда получает кадр 368x652, делаем так же
frame = Image.open(sys.argv[1]).convert("RGB").resize((368, 652))
sx, sy = frame.width / 720, frame.height / 1280

for name, (l, t, r, b) in SCREENS.items():
    crop = frame.crop((int(l*sx), int(t*sy), int(r*sx), int(b*sy)))
    crop.save(f"debug_{name}.png")
    ref = Image.open(f"{REF_DIR}/{name}.jpg")
    try:
        diff = np.mean(np.abs(h(crop) - h(ref)))
    except ValueError as e:
        diff = f"ошибка формы: {e}"
    print(f"{name:12} режим эталона={ref.mode} размер={ref.size} diff={diff}")