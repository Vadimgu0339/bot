import numpy as np

from clashroyalebuildabot.constants import ELIXIR_BOUNDING_BOX
from clashroyalebuildabot.constants import NUMBER_CONFIG
from clashroyalebuildabot.detectors.tower_hp import TowerHpTracker
from clashroyalebuildabot.namespaces.numbers import NumberDetection
from clashroyalebuildabot.namespaces.numbers import Numbers


class NumberDetector:
    @staticmethod
    def _calculate_elixir(image, window_size=10, threshold=50):
        crop = image.crop(ELIXIR_BOUNDING_BOX)
        std = np.array(crop).std(axis=(0, 2))
        rolling_std = np.convolve(
            std, np.ones(window_size) / window_size, mode="valid"
        )
        change_points = np.nonzero(rolling_std < threshold)[0]
        if len(change_points) == 0:
            elixir = 10
        else:
            elixir = (change_points[0] + window_size) * 10 // crop.width
        return elixir

    def __init__(self):
        self.trackers = {name: TowerHpTracker() for name in NUMBER_CONFIG}

    def reset(self):
        for tracker in self.trackers.values():
            tracker.reset()

    def run(self, image):
        pred = {}
        for name, (x, y, fill, empty) in NUMBER_CONFIG.items():
            bbox, hp = self.trackers[name].observe(image, x, y, fill, empty)
            pred[name] = NumberDetection(bbox, hp)

        elixir = self._calculate_elixir(image)
        pred["elixir"] = NumberDetection(ELIXIR_BOUNDING_BOX, elixir)

        return Numbers(**pred)
