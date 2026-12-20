from pathlib import Path
import yaml
from katacr.constants.label_list import idx2unit

data = yaml.safe_load(
    Path(r"katacr\yolov8\data_test.yaml").read_text(encoding="utf-8")
)
names = data["names"]
allowed = set(names.values()) if isinstance(names, dict) else set(names)

root = Path(r"tests\dataset\images\part2")

for split in ("train", "val"):
    for path in sorted((root / split).glob("*.txt")):
        rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            print("EMPTY:", path)
            continue

        kept = []
        bad = []
        for number, row in enumerate(rows, 1):
            if len(row) != 6:
                bad.append(f"строка {number}: ожидалось 6 полей, получено {len(row)}")
                continue
            try:
                class_id = int(row[0])
                class_name = idx2unit[class_id]
            except (ValueError, KeyError):
                bad.append(f"строка {number}: неверный глобальный ID класса {row[0]!r}")
                continue
            if class_name in allowed:
                kept.append(class_name)

        if bad:
            print("BAD:", path, "; ".join(bad))
        elif not kept:
            print("NO_CLASSES_FOR_MODEL:", path, "метки:", sorted({row[0] for row in rows}))