import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

from katacr.constants.label_list import unit2idx


SIDE_IDS = {"ally": 0, "enemy": 1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    args = parser.parse_args()

    root = ET.parse(args.xml).getroot()
    converted = 0

    for image in root.findall("image"):
        name = image.attrib["name"]
        image_path = args.images / name
        if not image_path.is_file():
            raise FileNotFoundError(f"Не найден исходный кадр: {image_path}")

        width = float(image.attrib["width"])
        height = float(image.attrib["height"])
        lines = []

        for box in image.findall("box"):
            label = box.attrib["label"]
            if label not in unit2idx:
                raise ValueError(f"Неизвестный класс в XML: {label}")

            side_attr = box.find("./attribute[@name='side']")
            side = side_attr.text.strip() if side_attr is not None and side_attr.text else ""
            if side not in SIDE_IDS:
                raise ValueError(
                    f"Для {name}, класса {label} задан side={side!r}; "
                    "ожидалось ally или enemy"
                )

            x1 = float(box.attrib["xtl"])
            y1 = float(box.attrib["ytl"])
            x2 = float(box.attrib["xbr"])
            y2 = float(box.attrib["ybr"])
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Некорректная рамка в {name}: {(x1, y1, x2, y2)}")

            cx = (x1 + x2) / (2 * width)
            cy = (y1 + y2) / (2 * height)
            w = (x2 - x1) / width
            h = (y2 - y1) / height

            lines.append(
                f"{unit2idx[label]} {cx:.6f} {cy:.6f} "
                f"{w:.6f} {h:.6f} {SIDE_IDS[side]}"
            )

        image_path.with_suffix(".txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
        converted += 1

    print(f"Готово: обработано кадров — {converted}")


if __name__ == "__main__":
    main()