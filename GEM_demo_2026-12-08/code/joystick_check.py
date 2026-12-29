#!/usr/bin/env python3
"""Shows which joystick buttons are pressed, with the numbers pygame gives them.

    python3 joystick_check.py

Sends nothing to the car. Use it to find the two enable buttons for
lane_follow_node.py (starter code: buttons 6 and 7; 6 alone = disable) and to
see that axis 2 is the brake trigger (+1 released, -1 fully pressed).
Stop with Ctrl+C.
"""

import time

import pygame


def main():
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("No joystick connected")
        return
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    print(f"joystick: {joystick.get_name()}, {joystick.get_numbuttons()} buttons, {joystick.get_numaxes()} axes")
    print("press the buttons one at a time; a line is printed whenever something changes")
    before = None
    try:
        while True:
            pygame.event.pump()
            buttons = [i for i in range(joystick.get_numbuttons()) if joystick.get_button(i)]
            axes = [round(joystick.get_axis(i), 1) for i in range(joystick.get_numaxes())]
            now = (buttons, axes)
            if now != before:
                enable = "  <- ENABLE for lane_follow_node" if 6 in buttons and 7 in buttons else "  <- DISABLE" if 6 in buttons else ""
                brake = f"   brake (axis 2): {100 * (1 - axes[2]) / 2:.0f}%" if len(axes) > 2 else ""
                print(f"buttons pressed: {buttons or 'none'}{enable}   axes: {axes}{brake}")
                before = now
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
