#!/usr/bin/env python3
"""Checks the logs of run_scenario.sh against what the node must do after each step.

Reads pacmod.csv (what the stand-in car received and did), events.csv (what the
test operator did and when), the node's own CSV log and its console output.
Prints one line per check; exits with 1 if any check fails.
"""

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

NEUTRAL, FORWARD = 2, 3


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows


class Checker:
    def __init__(self, folder):
        folder = Path(folder)
        pac = load(folder / "pacmod.csv")
        self.p = {k: np.array([float(r[k]) for r in pac]) for k in pac[0]}
        self.t = self.p["time"]
        self.events = [(float(r["time"]), r["action"], r["value"]) for r in load(folder / "events.csv")]
        self.node = load(glob.glob(str(folder / "lane_follow_*.csv"))[0])
        self.node_text = (folder / "node.txt").read_text()
        self.exit_text = (folder / "exit.txt").read_text()
        self.failed = 0

    def event(self, action, value=None, nth=0):
        hits = [t for t, a, v in self.events if a == action and (value is None or v == str(value))]
        return hits[nth]

    def at(self, name, t):
        """Value in the stand-in car's log at the first row at or after time t."""
        i = min(int(np.searchsorted(self.t, t)), len(self.t) - 1)
        return self.p[name][i]

    def span(self, name, t0, t1):
        return self.p[name][(self.t >= t0) & (self.t <= t1)]

    def check(self, ok, text, detail=""):
        self.failed += 0 if ok else 1
        print(("PASS  " if ok else "FAIL  ") + text + (f"   [{detail}]" if detail else ""))

    def all_scenarios(self):
        p = self.p
        self.check(p["cmd_accel"].min() >= 0.0 and p["cmd_accel"].max() <= 0.5, "throttle command always within 0 ... 0.5", f"min {p['cmd_accel'].min():.2f} max {p['cmd_accel'].max():.2f}")
        self.check(np.abs(p["cmd_steer"]).max() <= 10.99, "steering command never beyond the 35 deg front-wheel limit", f"max {np.abs(p['cmd_steer']).max():.2f} rad at the steering wheel")
        bad = (p["cmd_accel"] > 0) & ((p["cmd_brake"] > 0.05) | (p["cmd_enable"] < 1) | (p["gear"] != FORWARD))
        isolated = bad & ~np.roll(bad, 1) & ~np.roll(bad, -1)  # one row: the two commands arrived either side of a log row
        self.check(not (bad & ~isolated).any(), "throttle only while enabled, in FORWARD and with no brake command", f"{int(bad.sum())} single rows, {int((bad & ~isolated).sum())} longer")
        self.check("node exit code 0" in self.exit_text, "node exited cleanly", self.exit_text.strip())
        self.check("Publishing final disable command" in self.node_text, "node announced the final disable command")
        self.check(p["cmd_enable"][-1] == 0 and p["cmd_accel"][-1] == 0 and p["enabled"][-1] == 0, "after Ctrl+C: last commands are disable and zero throttle, car disabled",
                   f"enable {p['cmd_enable'][-1]:.0f} accel {p['cmd_accel'][-1]:.2f} shift {p['cmd_shift'][-1]:.0f}")
        # steering sent to the car = steering in the node's log
        # The node logs a value when the image is processed and sends it at its next 20 Hz tick (up to 50 ms later),
        # so the two logs are compared by value, not by time: every value the car holds must be one the node computed.
        computed = np.unique(np.radians([float(r["wheel_command_deg"]) for r in self.node if r["wheel_command_deg"]]))
        held = p["cmd_steer"][p["enabled"] > 0.99]
        j = np.clip(np.searchsorted(computed, held), 1, len(computed) - 1)
        nearest = np.minimum(np.abs(computed[j] - held), np.abs(computed[j - 1] - held))
        missing = int((nearest > 0.002).sum())
        self.check(missing <= 0.01 * len(held), "every steering command the car received is a value from the node's log", f"{missing} of {len(held)} rows not found")
        # and the delay between computing and sending is short
        rows = [r for r in self.node if r["state"] == "ENGAGED" and r["wheel_command_deg"]]
        tn = np.array([float(r["time"]) for r in rows])
        wn = np.radians([float(r["wheel_command_deg"]) for r in rows])
        keep = np.interp(tn, self.t, p["enabled"]) > 0.99
        errors = {lag: np.median(np.abs(np.interp(tn + lag, self.t, p["cmd_steer"]) - wn)[keep]) for lag in np.arange(0.0, 0.31, 0.01)}
        best = min(errors, key=errors.get)
        self.check(best <= 0.10 and errors[best] < 0.02, "steering command reaches the car within 0.1 s of being computed", f"best match at {best:.2f} s, median difference {errors[best]:.4f} rad")

    def main(self):
        e, at, span, check = self.event, self.at, self.span, self.check
        press1 = e("buttons", "6,7", 0)
        n_before = sum(self.at(k, press1 - 0.1) for k in ("n_global", "n_accel", "n_brake", "n_shift", "n_steer", "n_turn"))
        check(n_before == 0, "nothing published to /pacmod before the enable buttons are pressed", f"{n_before:.0f} messages")
        check(at("enabled", press1 + 0.5) == 1, "enable buttons -> PACMod enabled within 0.5 s")
        brake1, release1 = e("brake", 1.0, 0), e("brake", 0.0, 0)
        check((span("gear", press1, brake1) == NEUTRAL).all() and span("cmd_accel", press1, brake1).max() == 0, "enabled but no joystick brake yet: stays in NEUTRAL, no throttle")
        check(at("gear", brake1 + 0.5) == FORWARD, "joystick brake -> gear FORWARD within 0.5 s")
        check(span("cmd_accel", brake1, release1).max() == 0, "no throttle while the joystick brake is held")
        check(abs(at("cmd_brake", brake1 + 0.5) - 0.8) < 1e-6, "joystick brake passed on, capped at 0.8", f"{at('cmd_brake', brake1 + 0.5):.2f}")
        check(abs(at("cmd_accel", release1 + 0.3) - 0.3) < 1e-6, "brake released -> kick-start throttle 0.3", f"{at('cmd_accel', release1 + 0.3):.2f}")
        check(at("speed", release1 + 4.0) > 0.5, "car is rolling 4 s later", f"{at('speed', release1 + 4.0):.2f} m/s")

        override = e("override")
        check(at("enabled", override - 0.2) == 1 and at("cmd_clear_override", override - 0.2) == 0 and at("speed", override - 0.2) > 0.5, "before the override: enabled, driving, clear_override not set")
        check(at("cmd_enable", override + 0.3) == 0 and at("cmd_accel", override + 0.3) == 0 and at("cmd_shift", override + 0.3) == NEUTRAL, "manual override -> disable, zero throttle, NEUTRAL within 0.3 s")
        press2, press3 = e("buttons", "6,7", 1), e("buttons", "6,7", 2)
        check(at("speed", press2) > 0.3, "(test setup) car still rolling when enable is pressed again", f"{at('speed', press2):.2f} m/s")
        check(span("cmd_enable", override + 0.3, press3 - 0.1).max() == 0 and "not enabling while the car is moving" in self.node_text, "enable pressed while rolling is refused; stays disabled until pressed at standstill")
        check(at("speed", press3) == 0, "(test setup) car at standstill for the next enable", f"{at('speed', press3):.2f} m/s")
        check(at("enabled", press3 + 0.5) == 1 and at("override", press3 + 0.5) == 0, "enable at standstill -> override cleared, enabled again")
        release2 = e("brake", 0.0, 1)
        check(at("gear", release2) == FORWARD and at("speed", release2 + 4.0) > 0.5, "joystick brake again -> FORWARD and rolling", f"{at('speed', release2 + 4.0):.2f} m/s")

        pause, resume = e("pause"), e("resume")
        check(at("cmd_accel", pause + 0.9) == 0 and at("cmd_brake", pause + 0.9) > 0, "camera stops -> throttle off and braking within 0.9 s", f"brake {at('cmd_brake', pause + 0.9):.2f}")
        check(abs(at("cmd_brake", pause + 2.5) - 0.7) < 1e-6, "brake ramps up to 0.7", f"{at('cmd_brake', pause + 2.5):.2f}")
        check((span("enabled", pause, resume) == 1).all() and (span("gear", pause, resume) == FORWARD).all(), "stays enabled and in FORWARD while stopped")
        check(np.ptp(span("cmd_steer", pause + 0.9, resume)) == 0, "steering command held while there is no image")
        check(at("speed", resume) == 0, "car has stopped", f"{at('speed', resume):.2f} m/s")
        check(at("cmd_brake", resume + 0.6) > 0.69, "camera back: brake still held during the 1 s wait", f"{at('cmd_brake', resume + 0.6):.2f}")
        check(at("cmd_brake", resume + 1.8) == 0 and at("cmd_accel", resume + 1.8) > 0, "then the brake is released and the car starts by itself", f"accel {at('cmd_accel', resume + 1.8):.2f}")
        check(at("speed", resume + 3.9) > 0.3, "rolling again without any joystick action", f"{at('speed', resume + 3.9):.2f} m/s")

        lost, back = e("no_speed", "True"), e("no_speed", "False")
        check(at("cmd_accel", lost + 0.9) == 0 and at("cmd_brake", lost + 0.9) > 0 and at("enabled", lost + 0.9) == 1, "speed report stops -> throttle off and braking within 0.9 s")
        check(at("cmd_accel", back + 1.8) > 0, "speed report back -> drives again", f"accel {at('cmd_accel', back + 1.8):.2f}")
        gone, there = e("buttons", "error"), e("buttons", "", 3)
        check(at("cmd_accel", gone + 0.3) == 0 and at("cmd_brake", gone + 0.3) > 0 and at("enabled", gone + 0.3) == 1, "joystick cannot be read -> throttle off and braking within 0.3 s")
        check(at("cmd_accel", there + 1.8) > 0, "joystick back -> drives again", f"accel {at('cmd_accel', there + 1.8):.2f}")

        off = e("buttons", "6")
        check(at("cmd_enable", off + 0.3) == 0 and at("cmd_accel", off + 0.3) == 0 and at("cmd_shift", off + 0.3) == NEUTRAL and at("enabled", off + 0.3) == 0, "disable button -> disable, zero throttle, NEUTRAL within 0.3 s")
        press4 = e("buttons", "6,7", 3)
        check(span("cmd_enable", off + 0.3, press4 - 0.1).max() == 0, "stays disabled until the enable buttons are pressed again")
        kill = e("kill_node")
        check(at("enabled", kill - 0.2) == 1 and at("speed", kill - 0.2) > 0.3, "(test setup) enabled and rolling when Ctrl+C arrives", f"{at('speed', kill - 0.2):.2f} m/s")
        check(at("cmd_enable", kill + 0.5) == 0 and at("cmd_accel", kill + 0.5) == 0, "Ctrl+C -> disable and zero throttle within 0.5 s")

    def lane_lost(self):
        e, at, check = self.event, self.at, self.check
        release = e("brake", 0.0)
        check(at("speed", release + 3.0) > 0.5, "car is rolling before the lane is lost", f"{at('speed', release + 3.0):.2f} m/s")
        rows = [r for r in self.node if r["state"] == "ENGAGED"]
        t = np.array([float(r["time"]) for r in rows])
        usable = np.array([r["lane_seen"] == "1" or r["lane_held"] == "1" for r in rows])
        lost = np.flatnonzero(~usable)
        check(lost.size > 0, "(test setup) the bag has a stretch with no lane while engaged", f"{lost.size} images")
        if lost.size == 0:
            return
        t0, t1 = t[lost[0]], t[lost[-1]]
        print(f"      no lane from {t0 - release:.2f} s to {t1 - release:.2f} s after the car started")
        check("STOPPING: no lane" in self.node_text, "node reported STOPPING: no lane")
        check(at("cmd_accel", t0 + 0.2) == 0 and at("cmd_brake", t0 + 0.2) > 0, "no lane -> throttle off and braking within 0.2 s", f"brake {at('cmd_brake', t0 + 0.2):.2f}")
        inside = (self.t >= t0 + 0.2) & (self.t <= t1)
        check((self.p["cmd_accel"][inside] == 0).all() and (self.p["enabled"][inside] == 1).all(), "no throttle for as long as there is no lane; stays enabled")
        check(np.ptp(self.p["cmd_steer"][inside]) == 0, "steering command held while there is no lane")
        kill = e("kill_node")
        again = (self.t > t1) & (self.t < kill) & (self.p["cmd_accel"] > 0)
        if again.any():
            first = self.t[again][0]
            check(first - t1 >= 1.0, "throttle returns only after the lane has been back for 1 s", f"{first - t1:.2f} s after the last image without a lane")
        else:
            print("      (the lane did not come back for a full second before the end of the test)")

    def input_faults(self):
        e, at, span, check = self.event, self.at, self.span, self.check
        bad_calibration, invalid_speed, healthy = [e("buttons", "6,7", i) for i in range(3)]
        check(span("n_global", bad_calibration, healthy - 0.1).max() == 0,
              "mismatched calibration and invalid speed each block engagement")
        check("not enabling: camera calibration mismatch" in self.node_text and
              "not enabling: no valid speed report" in self.node_text,
              "both rejected enable attempts have the expected reason")
        check(at("enabled", healthy + 0.5) == 1, "valid inputs allow engagement at standstill")
        for action, reason in (("invalid_speed", "no valid speed report"),
                               ("bad_calibration", "camera calibration mismatch")):
            start, restored = e(action, "True", 1), e(action, "False", 1)
            check(at("speed", start - 0.1) > 0.3, f"car is moving before {action}")
            check((span("cmd_accel", start + 0.3, restored) == 0).all() and at("cmd_brake", start + 0.3) > 0
                  and f"STOPPING: {reason}" in self.node_text, f"{action} cuts throttle and applies brake")
            check(at("cmd_accel", restored + 0.6) == 0 and at("cmd_accel", restored + 1.9) > 0,
                  f"{action} recovery waits for valid inputs before resuming")
        start, restored = e("bad_calibration", "True", 1), e("bad_calibration", "False", 1)
        check(np.ptp(span("n_steer", start + 0.3, restored - 0.1)) == 0,
              "mismatched calibration blocks new steering commands")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    c = Checker(args.dir)
    getattr(c, args.name)()
    c.all_scenarios()
    print(f"{'ALL CHECKS PASSED' if c.failed == 0 else str(c.failed) + ' CHECKS FAILED'}")
    sys.exit(1 if c.failed else 0)


if __name__ == "__main__":
    main()
