"""Test stand-in for pygame, used only by test_tools/run_scenario.sh.

The pressed buttons are read from the text file named by FAKE_JOYSTICK_FILE:
"6,7" = buttons 6 and 7 pressed, empty = none, "error" = the joystick cannot be read.
"""

import os


class error(Exception):
    pass


def init():
    pass


class _Event:
    def __init__(self):
        self.buttons = []

    def pump(self):
        try:
            with open(os.environ.get("FAKE_JOYSTICK_FILE", "/tmp/fake_joystick")) as f:
                text = f.read().strip()
        except OSError:
            text = ""
        if text == "error":
            raise error("joystick cannot be read")
        self.buttons = text.split(",")


class _Joystick:
    def init(self):
        pass

    def get_button(self, index):
        return int(str(index) in event.buttons)


class _Joysticks:
    @staticmethod
    def init():
        pass

    @staticmethod
    def get_count():
        return 1

    @staticmethod
    def Joystick(index):
        return _Joystick()


event = _Event()
joystick = _Joysticks()
