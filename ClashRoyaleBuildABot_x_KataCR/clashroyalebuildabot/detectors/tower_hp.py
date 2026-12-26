import time

import numpy as np

BAR_WIDTH = 40
SEARCH_UP, SEARCH_DOWN = 10, 14  # область поиска вокруг старой координаты y
X_SHIFTS = (0, -1, 1, -2, 2)
COLOUR_THRESHOLD = 30
MIN_ROW_MATCH = 0.9
MIN_ROWS = 2
DESTROYED_AFTER_SECONDS = 2.0
DARK_THRESHOLD = 12  # строже обычного: обломки тоже бывают тёмно-серыми
MIN_DARK_RUN = 8


def find_bar(image, x, y, fill_colour, empty_colour):
    """Возвращает (bbox, hp) или None, если полоски не видно."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    top = y - SEARCH_UP
    best = None

    for dx in X_SHIFTS:
        area = pixels[top : y + SEARCH_DOWN, x + dx : x + dx + BAR_WIDTH]
        to_fill = np.abs(area - fill_colour).mean(axis=2)
        to_empty = np.abs(area - empty_colour).mean(axis=2)
        fill = (to_fill < COLOUR_THRESHOLD) & (to_fill <= to_empty)
        empty = (to_empty < COLOUR_THRESHOLD) & ~fill

        # score[row, k]: сколько пикселей подходят под схему
        # "первые k заполнены, остальные пустые"
        zeros = np.zeros((len(area), 1), int)
        fills = np.hstack([zeros, fill.cumsum(axis=1)])
        empties = np.hstack([zeros, empty.cumsum(axis=1)])
        score = fills + (empties[:, -1:] - empties)

        edge = score.argmax(axis=1)
        match = score.max(axis=1)
        good = match >= MIN_ROW_MATCH * BAR_WIDTH

        start = 0
        while start < len(good):
            end = start
            while end < len(good) and good[end]:
                end += 1
            if end - start >= MIN_ROWS:
                quality = (match[start:end].mean(), end - start)
                if best is None or quality > best[0]:
                    # тёмная рамка выглядит как пустая полоска (edge == 0),
                    # поэтому берём только строки, где есть заполнение
                    filled = [k for k in edge[start:end] if k > 0]
                    hp = 0.01
                    if filled:
                        hp = min(1.0, float(np.median(filled)) / (BAR_WIDTH - 1))
                        hp = max(0.01, hp)
                    bbox = (x + dx, top + start, x + dx + BAR_WIDTH, top + end)
                    best = (quality, bbox, hp)
            start = end + 1

    return None if best is None else best[1:]


def empty_part_visible(image, bbox, empty_colour):
    """Видна ли тёмная пустая часть у правого края прежней полоски."""
    left, top, right, bottom = bbox
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    area = pixels[top - 1 : bottom + 1, left : right + 2]
    dark = np.abs(area - empty_colour).mean(axis=2) < DARK_THRESHOLD

    rows = 0
    for row in dark:
        # сплошной тёмный отрезок, который кончается у правого края
        for end in range(len(row), len(row) - 5, -1):
            if row[end - MIN_DARK_RUN : end].all():
                rows += 1
                break
        if rows == 2:
            return True
    return False


class TowerHpTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.hp = 1.0
        self.seen = False
        self.destroyed = False
        self.lost_since = None
        self.bbox = None

    def observe(self, image, x, y, fill_colour, empty_colour, now=None):
        """Обрабатывает кадр и возвращает (bbox, hp)."""
        found = find_bar(image, x, y, fill_colour, empty_colour)
        present = False
        if found is not None:
            self.bbox = found[0]
        elif self.bbox is not None:
            present = empty_part_visible(image, self.bbox, empty_colour)

        bbox = self.bbox or (x, y, x + BAR_WIDTH, y + 8)
        hp = self.update(None if found is None else found[1], now, present)
        return bbox, hp

    def update(self, found_hp, now=None, present=False):
        now = time.monotonic() if now is None else now
        if self.destroyed:
            return 0.0

        if found_hp is not None:
            self.hp, self.seen, self.lost_since = found_hp, True, None
        elif present:
            # полоска на месте, но доля не читается (вспышка при уроне)
            self.lost_since = None
        elif self.seen:
            if self.lost_since is None:
                self.lost_since = now
            elif now - self.lost_since >= DESTROYED_AFTER_SECONDS:
                self.destroyed = True
                return 0.0

        return self.hp
