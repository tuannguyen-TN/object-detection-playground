"""nero_test0.py: save the arm's current pose, run test0, then come back. Over CAN.

    python nero_test0.py test0.json            # dry run: save the pose, print the plan
    python nero_test0.py test0.json --live     # really move (asks you to type "move")
    python nero_test0.py test0.json --live --no-pause --speed 20

The moves, for test0's two rows (zero pose, then the startup pose):
  1. current pose -> row 1 (the upright zero pose)
  2. row 1 -> row 2 (the startup pose)
  3. row 2 -> row 1 (back the way it came)
  4. row 1 -> the saved pose
The way back retraces the way out, so the arm only travels paths it has already
travelled. A direct jump from row 2 to the saved pose would take an unchecked path.

Safety, built into the code:
  * Dry run unless --live. With --live, nothing is sent until you type "move", and
    it waits for Enter before each move (unless --no-pause).
  * Every target must be inside the NERO's joint ranges from the user manual. The
    saved pose is pulled just inside them if needed, and the program says so.
  * LimitedArm allows only the calls this program needs. disable() and reset() are
    blocked, because both drop the arm. move_j() only accepts the poses in the plan.
  * Speed is capped at MAX_SPEED percent (the SOP uses 20%).
  * While a move runs, every joint must stay between where it started and where it's
    going, plus ENVELOPE_DEG. If one leaves that range, or you press Ctrl+C during a
    move, it calls electronic_emergency_stop(), the SDK's stop that lowers the arm
    slowly. If the arm reports a problem (collision, limit), nothing more is sent.
  * At the end the arm stays enabled, holding the saved pose. Finish with your SOP.

Before running (your SOP, "Move from rest to the startup position"):
  * Teammates know. Someone is at the hardware emergency stop, ready to support the arm.
  * The whole motion path is clear: the arm stands upright on the way.
  * The syringe tubing is disconnected or slack (the SOP connects it after positioning).
  * The web UI is closed everywhere: only one controller at a time.
  * Unplug the adapter's USB cable and plug it back in (this Mac needs a replug per run).

Setup (same as nero_can_test.py):
  brew install libusb
  pip install -U python-can gs_usb pyusb "git+https://github.com/agilexrobotics/pyAgxArm.git"
"""
import argparse
import json
import math
import os
import time

import usb.backend.libusb1
import usb.core
import usb.util
from can.interfaces.gs_usb import GsUsbBus
# the USB driver python-can uses for candleLight adapters
from gs_usb.gs_usb import GsUsb
from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config

BITRATE = 1_000_000  # the NERO's CAN bus runs at 1 Mbit/s
CANDLELIGHT_IDS = {"idVendor": 0x1D50,
                   "idProduct": 0x606F}  # 7504 and 24687 in ioreg
REPLUG_WAIT_S = 1.5  # time for macOS to see the adapter again after a USB reset

# NERO user manual, "Joint Motion Range" (degrees).
JOINT_LIMITS_DEG = [(-157, 157), (-15, 190), (-160, 160), (-60, 125),
                    (-160, 160), (-43, 58), (-90, 90)]
LIMIT_MARGIN_DEG = 0.5    # pull the saved pose this far inside a limit if it's outside
# slowest joints' top speed, from the manual; for timeouts
MAX_JOINT_SPEED_DEG_S = 180.0

DEFAULT_SPEED = 10        # percent of full speed
MAX_SPEED = 20            # the SOP's speed; LimitedArm refuses anything faster
ARRIVE_TOL_DEG = 1.0      # "arrived" means every joint is within this of its target
ENVELOPE_DEG = 3.0        # emergency stop if a joint goes this far outside its path
SETTLE_LIMIT_DEG = 3.0    # don't start if enabling moved a joint more than this
ENABLE_TIMEOUT_S = 5.0

FIRMWARE = {"default": "DEFAULT", "v111": "V111",
            "v112": "V112", "v120": "V120", "v121": "V121"}

ARM_STATUS_NAMES = {
    0x00: "NORMAL", 0x01: "EMERGENCY_STOP", 0x02: "NO_SOLUTION",
    0x03: "SINGULARITY_POINT", 0x04: "TARGET_POS_EXCEEDS_LIMIT",
    0x05: "JOINT_COMMUNICATION_ERR", 0x06: "JOINT_BRAKE_NOT_RELEASED",
    0x07: "COLLISION_OCCURRED", 0x09: "JOINT_STATUS_ERR", 0x0A: "OTHER_ERR",
}
# NORMAL, or brakes on because the motors are off
OK_BEFORE_ENABLE = {0x00, 0x06}

# Homebrew on Apple Silicon puts libusb in /opt/homebrew/lib, where pyusb doesn't look.
HOMEBREW_LIBUSB = "/opt/homebrew/lib/libusb-1.0.dylib"
if os.path.exists(HOMEBREW_LIBUSB):
    _default_get_backend = usb.backend.libusb1.get_backend
    usb.backend.libusb1.get_backend = lambda find_library=None: _default_get_backend(
        find_library=find_library or (lambda _name: HOMEBREW_LIBUSB))

# pyAgxArm hands python-can the adapter number as text ("0"); python-can needs 0.
# Also remember every connection that opens, so release_adapters() can close them all.
_original_gs_usb_init = GsUsbBus.__init__
OPEN_BUSES = []


def _gs_usb_init_with_number(self, channel, *args, **kwargs):
    if isinstance(channel, str) and channel.isdigit():
        channel = int(channel)
    if isinstance(kwargs.get("index"), str) and kwargs["index"].isdigit():
        kwargs["index"] = int(kwargs["index"])
    _original_gs_usb_init(self, channel, *args, **kwargs)
    OPEN_BUSES.append(self)


GsUsbBus.__init__ = _gs_usb_init_with_number


def deg(rad):
    return math.degrees(rad)


def fmt(joints):
    return "  ".join(f"J{i + 1}={deg(v):.1f}" for i, v in enumerate(joints))


# ---------------------------------------------------------------- the plan

def limit_problems(joints):
    """Joints outside the manual's ranges, as text. Empty if all are inside."""
    out = []
    for i, (v, (lo, hi)) in enumerate(zip(joints, JOINT_LIMITS_DEG)):
        if not lo <= deg(v) <= hi:
            out.append(f"J{i + 1}={deg(v):.1f} (range {lo} to {hi})")
    return out


def clamp_into_limits(joints):
    """The pose with any out-of-range joint pulled LIMIT_MARGIN_DEG inside. Returns (pose, notes)."""
    pose, notes = list(joints), []
    for i, (lo, hi) in enumerate(JOINT_LIMITS_DEG):
        d = deg(pose[i])
        if d < lo or d > hi:
            new = lo + LIMIT_MARGIN_DEG if d < lo else hi - LIMIT_MARGIN_DEG
            pose[i] = math.radians(new)
            notes.append(f"J{i + 1} reads {d:.1f} deg, outside its range ({lo} to {hi}); "
                         f"the way back stops at {new:.1f} deg instead")
    return pose, notes


def load_trajectory(path):
    """Read a web UI trajectory file like test0.json. Returns (name, list of 7-joint poses in rad).

    Each row is ["moveJ", j1..j7 in radians, flag]. The flag is 0 in test0; in the
    lab's Pick Up trajectory it's 1 at the pick and place points, so it looks like the
    gripper flag. This program doesn't drive a gripper, so it only accepts 0.
    """
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        raise SystemExit(
            f"Can't find {path}. Put test0.json next to this script, or pass its path.")
    except json.JSONDecodeError as e:
        raise SystemExit(f"{path} isn't valid JSON: {e}")
    if not isinstance(data, dict) or "trajData" not in data:
        raise SystemExit(
            f"{path} isn't a single trajectory like test0.json (it needs trajData).")
    poses = []
    for n, row in enumerate(data["trajData"], 1):
        if not row or row[0] != "moveJ":
            raise SystemExit(f"Row {n} of {path} is {row[0] if row else 'empty'}: "
                             "this program only runs moveJ rows.")
        if len(row) != 9:
            raise SystemExit(f"Row {n} has {len(row) - 1} numbers; a moveJ row has 7 joint "
                             "angles and a flag.")
        joints, flag = [float(v) for v in row[1:8]], row[8]
        if flag != 0:
            raise SystemExit(f"Row {n} has flag {flag} (gripper action?); this program "
                             "doesn't drive a gripper.")
        problems = limit_problems(joints)
        if problems:
            raise SystemExit(
                f"Row {n} is outside the NERO's joint ranges: " + ", ".join(problems))
        poses.append(joints)
    if not poses:
        raise SystemExit(f"{path} has no rows.")
    return data.get("trajName") or os.path.basename(path), poses


def build_plan(name, rows, current, home):
    """Out through every row, back through them in reverse, then to home. List of (label, start, target)."""
    plan, prev, prev_label = [], current, "current pose"
    for i, pose in enumerate(rows, 1):
        plan.append((f"{prev_label} -> {name} row {i}", prev, pose))
        prev, prev_label = pose, f"{name} row {i}"
    for i in range(len(rows) - 1, 0, -1):  # retrace the way out
        plan.append(
            (f"{prev_label} -> {name} row {i} (back the way it came)", prev, rows[i - 1]))
        prev, prev_label = rows[i - 1], f"{name} row {i}"
    plan.append((f"{prev_label} -> saved pose", prev, home))
    return plan


def describe_move(start, target):
    changes = [f"J{i + 1} {deg(s):.1f}->{deg(t):.1f}"
               for i, (s, t) in enumerate(zip(start, target)) if abs(deg(t - s)) >= 0.05]
    biggest = max(abs(deg(t - s)) for s, t in zip(start, target))
    return (", ".join(changes) or "no change") + f"   (largest change {biggest:.1f} deg)"


def save_pose(path, joints):
    """Save the pose in the same format as test0.json."""
    data = {"createTime": time.strftime("%Y-%m-%d %H:%M:%S"),
            "remark": "saved by nero_test0.py before moving",
            "trajData": [["moveJ", *[round(v, 6) for v in joints], 0]],
            "trajName": os.path.splitext(os.path.basename(path))[0]}
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def timeout_for(start, target, speed):
    biggest = max(abs(deg(t - s)) for s, t in zip(start, target))
    return 5.0 + 3.0 * biggest / (MAX_JOINT_SPEED_DEG_S * speed / 100.0)


# ---------------------------------------------------------------- the arm

class LimitedArm:
    """Wraps the pyAgxArm robot and allows only what this program needs.

    Everything else, including disable(), reset(), move_l(), move_p(), and move_js(),
    raises an error here instead of reaching the arm.
    """
    ALLOWED = {"connect", "disconnect", "get_joint_angles", "get_flange_pose", "get_arm_status",
               "get_firmware", "enable", "set_normal_mode", "electronic_emergency_stop"}

    def __init__(self, robot):
        self._robot = robot
        self.approved = []  # the only poses move_j() will send; filled in from the plan

    def set_speed_percent(self, percent):
        if not 0 < percent <= MAX_SPEED:
            raise PermissionError(
                f"speed {percent}% is blocked; the limit is {MAX_SPEED}%")
        return self._robot.set_speed_percent(percent)

    def move_j(self, target):
        target = list(target)
        if not any(len(p) == 7 and all(abs(a - b) < 1e-9 for a, b in zip(p, target))
                   for p in self.approved):
            raise PermissionError(
                "move_j() is blocked: that pose isn't in the plan")
        if limit_problems(target):
            raise PermissionError(
                "move_j() is blocked: " + ", ".join(limit_problems(target)))
        return self._robot.move_j(target)

    def __getattr__(self, name):
        if name not in self.ALLOWED:
            raise PermissionError(f"{name}() is blocked in this program")
        return getattr(self._robot, name)


def replug_adapters():
    """Software replug (USB reset) of the adapter. Talks only to the adapter."""
    for dev in usb.core.find(find_all=True, **CANDLELIGHT_IDS):
        try:
            dev.reset()
        except usb.core.USBError:
            pass  # macOS reconnects the adapter during the reset, which can raise; that's fine
        usb.util.dispose_resources(dev)
    time.sleep(REPLUG_WAIT_S)


def release_adapters():
    """Close every connection this run opened, then switch the adapter's CAN side off.

    Taking the adapter off the bus is like unplugging the cable: the arm keeps
    holding its last commanded pose.
    """
    for bus in OPEN_BUSES:
        try:
            bus.shutdown()
        except Exception:
            pass
        try:
            usb.util.dispose_resources(bus.gs_usb.gs_usb)
        except Exception:
            pass
    OPEN_BUSES.clear()
    for adapter in GsUsb.scan():
        adapter.stop()
        usb.util.dispose_resources(adapter.gs_usb)


def count_adapters():
    devices = list(usb.core.find(find_all=True, **CANDLELIGHT_IDS))
    for d in devices:
        usb.util.dispose_resources(d)
    return len(devices)


def wait_for(getter, timeout):
    """pyAgxArm getters return None until the first message arrives. Keep asking."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = getter()
        if value is not None:
            return value
        time.sleep(0.02)
    return None


def connect(adapter, firmware):
    # keep pyAgxArm's connection at 1 Mbit/s
    os.environ["CAN_BITRATE"] = str(BITRATE)
    replug_adapters()
    cfg = create_agx_arm_config(robot=ArmModel.NERO,
                                firmeware_version=getattr(
                                    NeroFW, FIRMWARE[firmware]),
                                interface="gs_usb", channel=adapter)  # "firmeware" is the SDK's spelling
    robot = LimitedArm(AgxArmFactory.create_arm(cfg))
    robot.connect()
    if wait_for(robot.get_joint_angles, 2.0) is None:
        close_arm(robot)
        raise SystemExit("No readings from the arm, so nothing was sent. Unplug the adapter's "
                         "USB cable, plug it back in, and run again.")
    return robot


def close_arm(robot):
    try:
        robot.disconnect()
    except Exception:
        pass  # no disconnect() or already broken; release_adapters() cleans up


def status_name(status):
    code = int(getattr(status.msg, "arm_status", -1))
    return code, ARM_STATUS_NAMES.get(code, hex(code))


def enable(robot):
    """Enable the motors: the brakes release and the motors hold the arm's pose."""
    end = time.monotonic() + ENABLE_TIMEOUT_S
    while time.monotonic() < end:
        if robot.enable():
            return True
        time.sleep(0.01)
    return False


def wait_until_at(robot, start, target, timeout):
    """Wait for every joint to reach target, watching each one stays on its path."""
    lo = [min(s, t) - math.radians(ENVELOPE_DEG)
          for s, t in zip(start, target)]
    hi = [max(s, t) + math.radians(ENVELOPE_DEG)
          for s, t in zip(start, target)]
    t0 = time.monotonic()
    # motion_status still reads "done" for a moment after a new command
    time.sleep(0.3)
    worst = None
    while time.monotonic() - t0 < timeout:
        reading = robot.get_joint_angles()
        if reading is None:
            time.sleep(0.02)
            continue
        joints = list(reading.msg)
        for i, v in enumerate(joints):
            if not lo[i] <= v <= hi[i]:
                robot.electronic_emergency_stop()
                raise SystemExit(f"\nJ{i + 1} is at {deg(v):.1f} deg, more than {ENVELOPE_DEG:g} deg "
                                 f"outside its path ({deg(start[i]):.1f} -> {deg(target[i]):.1f}). "
                                 "Emergency stop sent. Follow your SOP to recover.")
        status = robot.get_arm_status()
        if status is not None:
            code, name = status_name(status)
            if code != 0:
                raise SystemExit(f"\nThe arm reported {name} and stopped this move. Nothing more "
                                 f"was sent. Joints now: {fmt(joints)}. The arm is enabled: "
                                 "follow your SOP.")
        worst = max(abs(deg(v - t)) for v, t in zip(joints, target))
        finished = status is not None and getattr(
            status.msg, "motion_status", None) == 0
        if worst <= ARRIVE_TOL_DEG and finished:
            return
        time.sleep(0.02)
    off = "no reading" if worst is None else f"{worst:.1f} deg off"
    raise SystemExit(f"\nThe arm didn't arrive within {timeout:.0f} s ({off}). Nothing more was "
                     "sent. The arm is still enabled: follow your SOP.")


def run_plan(robot, plan, speed, pause):
    print("\nEnabling the motors (the brakes release; the arm should hold still)...")
    if not enable(robot):
        raise SystemExit(f"  Couldn't enable within {ENABLE_TIMEOUT_S:g} s. Nothing moved. "
                         "Check the arm's state with your SOP before trying again.")

    print("Switching to CAN control (normal mode)...")
    robot.set_normal_mode()
    time.sleep(1.0)
    status = wait_for(robot.get_arm_status, 1.0)
    mode = str(getattr(status.msg, "ctrl_mode", "unknown")
               ) if status else "unknown"
    code, name = status_name(status) if status else (-1, "no reading")
    print(f"  control mode: {mode}   arm status: {name}")
    if "ETHERNET" in mode.upper():
        raise SystemExit("  The arm is still under web UI (Ethernet) control, so nothing will "
                         "move. Close the web UI everywhere and try again. The arm is enabled "
                         "and holding still: follow your SOP.")
    if code != 0:
        raise SystemExit(f"  Arm status is {name}, not NORMAL, so nothing will move. "
                         "The arm is enabled: follow your SOP.")

    now = list(wait_for(robot.get_joint_angles, 1.0).msg)
    settle = max(abs(deg(a - b)) for a, b in zip(now, plan[0][1]))
    if settle > SETTLE_LIMIT_DEG:
        raise SystemExit(f"  A joint moved {settle:.1f} deg while enabling (limit "
                         f"{SETTLE_LIMIT_DEG:g}), so nothing more will be sent. "
                         "The arm is enabled: follow your SOP.")

    robot.set_speed_percent(speed)
    print(f"Speed set to {speed}%.")

    for k, (label, start, target) in enumerate(plan, 1):
        print(
            f"\nMove {k}/{len(plan)}: {label}\n  {describe_move(start, target)}")
        if pause:
            try:
                input(
                    "  Check the path is clear, then press Enter to start (Ctrl+C stops here): ")
            except (KeyboardInterrupt, EOFError):
                raise SystemExit(f"\nStopped before move {k}. Nothing more was sent. The arm is "
                                 "enabled and holding still: follow your SOP.")
        robot.move_j(target)
        wait_until_at(robot, start, target, timeout_for(start, target, speed))
        print("  arrived")

    print("\nDone: test0 and back. The arm is enabled, holding the saved pose. Finish with "
          "your SOP (support the arm before disabling). This program never calls disable() "
          "or reset(), because both drop the arm.")


def main():
    p = argparse.ArgumentParser(
        description="Save the current pose, run test0, come back.")
    p.add_argument("trajectory", nargs="?", default="test0.json",
                   help="web UI trajectory file with moveJ rows (default test0.json)")
    p.add_argument("--live", action="store_true",
                   help="really move the arm (default: dry run)")
    p.add_argument("--speed", type=int, default=DEFAULT_SPEED,
                   help=f"percent of full speed, up to {MAX_SPEED} (default {DEFAULT_SPEED})")
    p.add_argument("--no-pause", action="store_true",
                   help="don't wait for Enter before each move")
    p.add_argument(
        "--save", help="where to save the current pose (default saved_pose_<time>.json)")
    p.add_argument("--firmware", default="v121", choices=sorted(FIRMWARE),
                   help="the arm's firmware (default v121, which nero_can_test.py reported)")
    p.add_argument("--adapter", type=int, default=0,
                   help="which candleLight adapter (default 0)")
    a = p.parse_args()
    if not 0 < a.speed <= MAX_SPEED:
        p.error(f"--speed must be between 1 and {MAX_SPEED}")

    # check the file before touching the arm
    name, rows = load_trajectory(a.trajectory)

    try:
        n_adapters = count_adapters()
    except usb.core.NoBackendError:
        raise SystemExit(
            "libusb isn't installed. Run `brew install libusb`, then try again.")
    if a.adapter >= n_adapters:
        raise SystemExit(
            "No candleLight adapter found. Check the cable and `ioreg -p IOUSB -w 0`.")

    robot = connect(a.adapter, a.firmware)
    try:
        current = list(robot.get_joint_angles().msg)
        status = wait_for(robot.get_arm_status, 2.0)
        if status is None:
            raise SystemExit("No arm status received, so nothing was sent.")
        code, sname = status_name(status)
        print(f"Connected. Current pose (deg): {fmt(current)}")
        print(
            f"Arm status: {sname}   control mode: {getattr(status.msg, 'ctrl_mode', 'unknown')}")
        if code not in OK_BEFORE_ENABLE:
            raise SystemExit(f"Arm status is {sname}, so nothing was sent. Sort it out with your "
                             "SOP first.")

        save_path = a.save or f"saved_pose_{time.strftime('%Y%m%d-%H%M%S')}.json"
        save_pose(save_path, current)
        print(f"Saved the current pose to {save_path}")

        home, notes = clamp_into_limits(current)
        for note in notes:
            print(f"Note: {note}.")
        plan = build_plan(name, rows, current, home)
        print(
            f"\nPlan at {a.speed}% speed, {'no pauses' if a.no_pause else 'pausing before each move'}:")
        for k, (label, start, target) in enumerate(plan, 1):
            print(f"  {k}. {label}\n     {describe_move(start, target)}")

        if not a.live:
            print("\nDry run: nothing was sent to the arm. Add --live to move it.")
            return

        print("\nCheck: teammates told, someone at the emergency stop ready to support the arm, "
              "whole path clear (it stands upright), tubing slack, web UI closed.")
        if input('Type "move" and press Enter to start (anything else cancels): ').strip() != "move":
            print("Cancelled. Nothing was sent to the arm.")
            return

        robot.approved = [target for _, _, target in plan]
        try:
            run_plan(robot, plan, a.speed, pause=not a.no_pause)
        except KeyboardInterrupt:
            robot.electronic_emergency_stop()
            raise SystemExit("\nCtrl+C during a move: emergency stop sent (the arm lowers "
                             "slowly). Follow your SOP to recover.")
    finally:
        close_arm(robot)


if __name__ == "__main__":
    try:
        main()
    finally:
        release_adapters()  # leave the adapter switched off, even after an error
