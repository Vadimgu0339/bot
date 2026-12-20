from io import BytesIO
import os
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from clashroyalebuildabot.bot import bot as bot_module
from clashroyalebuildabot.bot.bot import Bot
from clashroyalebuildabot.emulator import emulator as emulator_module
from clashroyalebuildabot.emulator.emulator import Emulator
from clashroyalebuildabot.namespaces import Screens


class GameScreenshotCaptureTests(unittest.TestCase):
    @staticmethod
    def _wait_until(predicate, timeout=1):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.005)
        return predicate()

    def test_worker_captures_only_in_game_and_stops(self):
        bot = Bot.__new__(Bot)
        bot.state = SimpleNamespace(screen=Screens.LOBBY)
        bot.should_run = True
        bot._game_screenshot_stop_event = threading.Event()
        bot._game_screenshot_thread = None

        screenshot = Image.new("RGB", (2, 2))
        emulator = SimpleNamespace(take_device_screenshot=lambda: screenshot)
        bot.emulator = emulator

        with tempfile.TemporaryDirectory() as screenshot_dir:
            with patch.object(
                bot_module, "GAME_SCREENSHOTS_DIR", screenshot_dir
            ):
                with patch.object(
                    Bot, "GAME_SCREENSHOT_INTERVAL_SECONDS", 0.05
                ):
                    with patch.object(
                        Bot,
                        "GAME_SCREENSHOT_POLL_INTERVAL_SECONDS",
                        0.005,
                    ):
                        bot._start_game_screenshot_worker()
                        try:
                            time.sleep(0.03)
                            self.assertEqual(os.listdir(screenshot_dir), [])

                            bot.state = SimpleNamespace(screen=Screens.IN_GAME)
                            self.assertTrue(
                                self._wait_until(
                                    lambda: len(os.listdir(screenshot_dir))
                                    >= 2
                                )
                            )

                            bot.state = SimpleNamespace(screen=Screens.LOBBY)
                            screenshot_count = len(os.listdir(screenshot_dir))
                            time.sleep(0.07)
                            self.assertEqual(
                                len(os.listdir(screenshot_dir)),
                                screenshot_count,
                            )
                        finally:
                            bot.stop()
                            worker = bot._game_screenshot_thread
                            bot._stop_game_screenshot_worker()

        self.assertIsNotNone(worker)
        self.assertFalse(worker.is_alive())

    def test_run_stops_screenshot_worker_with_bot(self):
        bot = Bot.__new__(Bot)
        bot.should_run = True
        bot.state = SimpleNamespace(screen=Screens.LOBBY)
        bot._game_screenshot_stop_event = threading.Event()
        bot._game_screenshot_thread = None
        bot.step = bot.stop

        bot.run()

        self.assertFalse(bot.should_run)
        self.assertTrue(bot._game_screenshot_stop_event.is_set())
        self.assertIsNone(bot._game_screenshot_thread)

    def test_device_screenshot_uses_adb_and_decodes_png(self):
        screenshot_buffer = BytesIO()
        Image.new("RGB", (3, 4), color="red").save(
            screenshot_buffer, format="PNG"
        )
        emulator = Emulator.__new__(Emulator)
        emulator.device_serial = "emulator-5554"

        with patch.object(
            emulator_module.subprocess,
            "run",
            return_value=SimpleNamespace(stdout=screenshot_buffer.getvalue()),
        ) as run:
            screenshot = emulator.take_device_screenshot()

        self.assertEqual(screenshot.size, (3, 4))
        self.assertEqual(screenshot.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(
            run.call_args.args[0][0:3],
            [
                emulator_module.ADB_PATH,
                "-s",
                "emulator-5554",
            ],
        )
        self.assertEqual(
            run.call_args.args[0][3:],
            ["exec-out", "screencap", "-p"],
        )
        self.assertTrue(run.call_args.kwargs["check"])


if __name__ == "__main__":
    unittest.main()
