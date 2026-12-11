import numpy as np

from clashroyalebuildabot.constants import DISPLAY_HEIGHT
from clashroyalebuildabot.constants import DISPLAY_WIDTH
from clashroyalebuildabot.constants import SCREENSHOT_HEIGHT
from clashroyalebuildabot.constants import SCREENSHOT_WIDTH
from clashroyalebuildabot.constants import TILE_HEIGHT
from clashroyalebuildabot.constants import TILE_INIT_X
from clashroyalebuildabot.constants import TILE_INIT_Y
from clashroyalebuildabot.constants import TILE_WIDTH
from clashroyalebuildabot.namespaces.units import Position
from clashroyalebuildabot.namespaces.units import UnitDetection
from clashroyalebuildabot.namespaces.units import Units
from katacr.constants.label_list import idx2unit

# KataCR names that differ from the bot's names by more than "-" vs "_"
KATACR_ALIASES = {
    "mini-pekka": "minipekka",
    "goblin-brawler": "brawler",
    "elixir-golem-big": "elixir_golem_large",
    "elixir-golem-mid": "elixir_golem_medium",
    "elixir-golem-small": "elixir_golem_small",
    "phoenix-big": "phoenix_large",
}

# Spell effects are not units, even if the bot has a Unit with that name
IGNORED_LABELS = {"giant-snowball"}

NAME_TO_UNIT = {
    getattr(Units, field).name: getattr(Units, field)
    for field in Units.__dataclass_fields__
}


def to_unit(label):
    """
    Convert a KataCR label to a bot Unit.
    Returns None for towers, health bars, emotes, spells etc.
    """
    if label in IGNORED_LABELS:
        return None
    name = KATACR_ALIASES.get(label)
    if name is None:
        name = label.replace("-evolution", "").replace("-", "_")
    return NAME_TO_UNIT.get(name)


class UnitDetector:
    def __init__(self, detector):
        self.detector = detector

    @staticmethod
    def _get_tile_xy(bbox):
        x = (bbox[0] + bbox[2]) * DISPLAY_WIDTH / (2 * SCREENSHOT_WIDTH)
        y = bbox[3] * DISPLAY_HEIGHT / SCREENSHOT_HEIGHT
        tile_x = round(((x - TILE_INIT_X) / TILE_WIDTH) - 0.5)
        tile_y = round(
            ((DISPLAY_HEIGHT - TILE_INIT_Y - y) / TILE_HEIGHT) - 0.5
        )
        return tile_x, tile_y

    def _post_process(self, pred):
        allies = []
        enemies = []
        for p in pred.tolist():
            # x1, y1, x2, y2, [track_id], conf, cls, side
            # track_id is missing when the tracker has no active tracks
            conf, cls, side = p[-3:]
            unit = to_unit(idx2unit[int(cls)])
            if unit is None:
                continue

            bbox = tuple(round(v) for v in p[:4])
            tile_x, tile_y = self._get_tile_xy(bbox)
            position = Position(bbox, conf, tile_x, tile_y)
            unit_detection = UnitDetection(unit, position)

            if int(side) == 0:
                allies.append(unit_detection)
            else:
                enemies.append(unit_detection)

        return allies, enemies

    def run(self, image):
        # The model expects BGR, PIL gives RGB
        bgr_image = np.ascontiguousarray(np.array(image)[..., ::-1])
        pred = self.detector.infer(bgr_image).boxes.data
        return self._post_process(pred)
