from copy import deepcopy
import os
import time

from loguru import logger

from clashroyalebuildabot.constants import MODELS_DIR
from clashroyalebuildabot.detectors.card_detector import CardDetector
from clashroyalebuildabot.detectors.number_detector import NumberDetector
from clashroyalebuildabot.detectors.screen_detector import ScreenDetector
from clashroyalebuildabot.detectors.unit_detector import UnitDetector
from clashroyalebuildabot.namespaces import State
from error_handling import WikifiedError
from katacr_detection.katacr_detection.detect import ComboDetector
from clashroyalebuildabot.namespaces.screens import Screens



class Detector:
    DECK_SIZE = 8

    def __init__(self, cards):
        if len(cards) != self.DECK_SIZE:
            raise WikifiedError(
                "005", f"You must specify all {self.DECK_SIZE} of your cards"
            )

        self.cards = deepcopy(cards)

        self.card_detector = CardDetector(self.cards)
        self.number_detector = NumberDetector()
        self.unit_detector = UnitDetector(
            ComboDetector(["finetune_smoke/detector1_100_images7/weights/best.onnx", 'katacr_detection/katacr_detection/models/detector2_v0.7.13.onnx'], enable_coordinate_filtering=False)
        )
        self.screen_detector = ScreenDetector()

    def run(self, image):
        logger.debug("Setting state...")
        retries = 3
        for attempt in range(retries):
            try:
                cards, ready = self.card_detector.run(image)
                allies, enemies = self.unit_detector.run(image)
                numbers = self.number_detector.run(image)
                screen = self.screen_detector.run(image)
                if screen in (Screens.LOBBY, Screens.END_OF_GAME):
                    self.number_detector.reset()

                state = State(allies, enemies, numbers, cards, ready, screen)
                return state
            except Exception as e:
                logger.error(
                    f"Detection failed on attempt {attempt + 1}: {str(e)}"
                )
                if attempt < retries - 1:
                    time.sleep(1)

        logger.error("All detection attempts failed. Returning default state.")
        return State([], [], [], [], False, None)
