"""nero_can_play.py: run test0 over CAN, then come back or stay where it ends.

    python nero_can_play.py test0.json            # dry run: print the plan, send nothing
    python nero_can_play.py test0.json --live     # really move (asks you to type "move")
    python nero_can_play.py test0.json --live --no-pause --speed 20
    python nero_can_play.py test0.json --live --return-to saved_pose_20261204-101500.json
    python nero_can_play.py test0.json --live --no-return

Where the run ends (pick one; the default is the first):
  (default)        come back to the pose the arm was in at the start. That pose is
                   saved to saved_pose_<time>.json first (or to --save FILE).
  --return-to FILE come back to the pose in FILE instead, for example the padded rest
                   pose after an earlier run left the arm at row 1. Nothing is saved.
  --no-return      stay at the trajectory's last row. Nothing is saved.

The moves, for test0's two rows (zero pose, then the startup pose):
  1. current pose -> row 1 (the upright zero pose)
  2. row 1 -> row 2 (the startup pose)          --no-return stops here
  3. row 2 -> row 1 (back the way it came)
  4. row 1 -> the saved pose (or the --return-to pose)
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
  * At the end the arm stays enabled, holding its last pose. Finish with your SOP.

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
NO_START_S = 3.0          # a move that hasn't started by now was probably refused
NEAR_LIMIT_DEG = 5.0      # joints this close to a limit get named when a move is refused
ENABLE_TIMEOUT_S = 5.0

FIRMWARE = {"default": "DEFAULT", "v111": "V111",
            "v112": "V112", "v120": "V120", "v121": "V121"}

ARM_STATUS_NAMES = {
    0x00: "NORMAL", 0x01: "EMERGENCY_STOP", 0x02: "NO_SOLUTION",
    0x03: "SINGULARITY_POINT", 0x04: "TARGET_POS_EXCEEDS_LIMIT",
    0x05: "JOINT_COMMUNICATION_ERR", 0x06: "JOINT_BRAKE_NOT_RELEASED",
    0x07: "COLLISION_OCCURRED", 0x09: "JOINT_STATUS_ERR", 0x0A: "OTHER_ERR",
}
# SINGULARITY_POINT means the arm can't do straight-line (Cartesian) moves from this pose.
# Joint moves (move_j) don't need that, and test0's row 1 (all joints at 0, upright) is a
# singular pose: the manual warns about J2-J5 at 0. So for this program it's only a notice.
SINGULARITY = 0x03
OK_DURING_JOINT_MOVES = {0x00, SINGULARITY}
# 0x06: brakes on because the motors are off
OK_BEFORE_ENABLE = {0x00, SINGULARITY, 0x06}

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


def near_limits(joints):
    """Joints within NEAR_LIMIT_DEG of the manual's limits, as text."""
    out = []
    for i, (v, (lo, hi)) in enumerate(zip(joints, JOINT_LIMITS_DEG)):
        d = deg(v)
        if d - lo < NEAR_LIMIT_DEG or hi - d < NEAR_LIMIT_DEG:
            out.append(f"J{i + 1}={d:.1f} (range {lo} to {hi})")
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


def read_rows(path):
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
        poses.append(joints)
    if not poses:
        raise SystemExit(f"{path} has no rows.")
    return data.get("trajName") or os.path.basename(path), poses


def load_trajectory(path):
    """The trajectory to run. Every row must be inside the NERO's joint ranges."""
    name, poses = read_rows(path)
    for n, joints in enumerate(poses, 1):
        problems = limit_problems(joints)
        if problems:
            raise SystemExit(f"Row {n} of {path} is outside the NERO's joint ranges: "
                             + ", ".join(problems))
    return name, poses


def load_saved_pose(path):
    """A pose saved by an earlier run (one moveJ row). It may sit just past a limit,
    like a rest pose set down by hand; clamp_into_limits() handles that."""
    _, poses = read_rows(path)
    if len(poses) != 1:
        raise SystemExit(
            f"{path} has {len(poses)} rows; a saved pose file has exactly one.")
    return poses[0]


def build_plan(name, rows, current, home=None, home_label="saved pose"):
    """Out through every row; then, if there's a home, back through them in reverse and
    on to home. With home=None the plan ends at the last row. List of (label, start, target)."""
    plan, prev, prev_label = [], current, "current pose"
    for i, pose in enumerate(rows, 1):
        plan.append((f"{prev_label} -> {name} row {i}", prev, pose))
        prev, prev_label = pose, f"{name} row {i}"
    if home is None:
        return plan  # --no-return: stay at the last row
    for i in range(len(rows) - 1, 0, -1):  # retrace the way out
        plan.append(
            (f"{prev_label} -> {name} row {i} (back the way it came)", prev, rows[i - 1]))
        prev, prev_label = rows[i - 1], f"{name} row {i}"
    plan.append((f"{prev_label} -> {home_label}", prev, home))
    return plan


def describe_move(start, target):
    changes = [f"J{i + 1} {deg(s):.1f}->{deg(t):.1f}"
               for i, (s, t) in enumerate(zip(start, target)) if abs(deg(t - s)) >= 0.05]
    biggest = max(abs(deg(t - s)) for s, t in zip(start, target))
    return (", ".join(changes) or "no change") + f"   (largest change {biggest:.1f} deg)"


def save_pose(path, joints):
    """Save the pose in the same format as test0.json."""
    data = {"createTime": time.strftime("%Y-%m-%d %H:%M:%S"),
            "remark": "saved by nero_can_play.py before moving",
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


def refusal_hint(target):
    close = near_limits(target)
    if not close:
        return ""
    return (" The target has joints near their limits: " + ", ".join(close) + ". The arm's own "
            "limits (web UI > System Settings > Joint Limit Settings) may be tighter than the "
            "manual's; if so, put them in JOINT_LIMITS_DEG at the top of this file.")


def wait_until_at(robot, start, target, timeout):
    """Wait for every joint to reach target, watching each one stays on its path."""
    lo = [min(s, t) - math.radians(ENVELOPE_DEG)
          for s, t in zip(start, target)]
    hi = [max(s, t) + math.radians(ENVELOPE_DEG)
          for s, t in zip(start, target)]
    must_move = max(abs(deg(t - s))
                    for s, t in zip(start, target)) > 2 * ARRIVE_TOL_DEG
    t0 = time.monotonic()
    # motion_status still reads "done" for a moment after a new command
    time.sleep(0.3)
    worst, started, noted = None, False, False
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
            if code == SINGULARITY and not noted:
                print("  (the arm reports SINGULARITY_POINT: normal near the upright zero pose, "
                      "and it only affects straight-line moves, so this joint move continues)")
                noted = True
            if code not in OK_DURING_JOINT_MOVES:
                raise SystemExit(f"\nThe arm reported {name} and stopped this move. Nothing more "
                                 f"was sent. Joints now: {fmt(joints)}."
                                 + refusal_hint(target) + " The arm is enabled: follow your SOP.")
        if not started:
            started = max(abs(deg(v - s)) for v, s in zip(joints, start)) > 0.5
            if must_move and not started and time.monotonic() - t0 > NO_START_S:
                raise SystemExit(f"\nThe arm didn't start this move within {NO_START_S:g} s, so it "
                                 f"probably refused the target. Nothing more was sent. Joints now: "
                                 f"{fmt(joints)}." + refusal_hint(target)
                                 + " The arm is enabled and holding still: follow your SOP.")
        worst = max(abs(deg(v - t)) for v, t in zip(joints, target))
        finished = status is not None and getattr(
            status.msg, "motion_status", None) == 0
        if worst <= ARRIVE_TOL_DEG and finished:
            return
        time.sleep(0.02)
    off = "no reading" if worst is None else f"{worst:.1f} deg off"
    raise SystemExit(f"\nThe arm didn't arrive within {timeout:.0f} s ({off}). Nothing more was "
                     "sent. The arm is still enabled: follow your SOP.")


def run_plan(robot, plan, speed, pause, end_label, firmware):
    print("\nEnabling the motors (the brakes release; the arm should hold still)...")
    if not enable(robot):
        raise SystemExit(f"  Couldn't enable within {ENABLE_TIMEOUT_S:g} s. Nothing moved. "
                         "Check the arm's state with your SOP before trying again.")

    if firmware in ("default", "v111"):
        print("Switching to CAN control (normal mode)...")
        robot.set_normal_mode()  # firmware 1.11 and older only; 1.12+ has CAN control by default
        time.sleep(1.0)
    else:
        print("Checking the arm is under CAN control...")
    status = wait_for(robot.get_arm_status, 1.0)
    mode = str(getattr(status.msg, "ctrl_mode", "unknown")
               ) if status else "unknown"
    code, name = status_name(status) if status else (-1, "no reading")
    print(f"  control mode: {mode}   arm status: {name}")
    if "ETHERNET" in mode.upper():
        raise SystemExit("  The arm is still under web UI (Ethernet) control, so nothing will "
                         "move. Close the web UI everywhere and try again. The arm is enabled "
                         "and holding still: follow your SOP.")
    if code not in OK_DURING_JOINT_MOVES:
        raise SystemExit(f"  Arm status is {name}, not NORMAL, so nothing will move. "
                         "The arm is enabled: follow your SOP.")

    now = list(wait_for(robot.get_joint_angles, 1.0).msg)
    moved = [(i, deg(b), deg(a)) for i, (a, b) in enumerate(zip(now, plan[0][1]))
             if abs(deg(a - b)) > SETTLE_LIMIT_DEG]
    if moved:
        what = ", ".join(f"J{i + 1} {s:.1f}->{n:.1f}" for i, s, n in moved)
        raise SystemExit(f"  A joint moved while enabling ({what}; limit {SETTLE_LIMIT_DEG:g} deg), "
                         "so nothing more will be sent. If an earlier run stopped partway "
                         "through a move, the arm may have just finished that move: run again "
                         "from the new pose. The arm is enabled: follow your SOP.")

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

    print(f"\nDone. The arm is enabled, holding {end_label}. Finish with your SOP "
          "(support the arm before disabling). This program never calls disable() or "
          "reset(), because both drop the arm.")


def main():
    p = argparse.ArgumentParser(
        description="Run test0, then come back or stay where it ends.")
    p.add_argument("trajectory", nargs="?", default="test0.json",
                   help="web UI trajectory file with moveJ rows (default test0.json)")
    p.add_argument("--live", action="store_true",
                   help="really move the arm (default: dry run)")
    p.add_argument("--speed", type=int, default=DEFAULT_SPEED,
                   help=f"percent of full speed, up to {MAX_SPEED} (default {DEFAULT_SPEED})")
    p.add_argument("--no-pause", action="store_true",
                   help="don't wait for Enter before each move")
    # where the run ends; pick at most one
    where = p.add_mutually_exclusive_group()
    where.add_argument("--save", metavar="FILE",
                       help="come back to the starting pose, saved to FILE (default "
                            "saved_pose_<time>.json)")
    where.add_argument("--return-to", metavar="FILE",
                       help="come back to the pose saved in FILE by an earlier run, instead of "
                            "the starting pose; nothing new is saved")
    where.add_argument("--no-return", action="store_true",
                       help="stay at the trajectory's last row instead of coming back; "
                            "nothing is saved")
    p.add_argument("--firmware", default="v121", choices=sorted(FIRMWARE),
                   help="the arm's firmware (default v121, which nero_can_test.py reported)")
    p.add_argument("--adapter", type=int, default=0,
                   help="which candleLight adapter (default 0)")
    a = p.parse_args()
    if not 0 < a.speed <= MAX_SPEED:
        p.error(f"--speed must be between 1 and {MAX_SPEED}")

    # check the files before touching the arm
    name, rows = load_trajectory(a.trajectory)
    return_pose = load_saved_pose(a.return_to) if a.return_to else None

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
        if code != 0x06:
            print("Note: the motors are already on, left enabled by an earlier run. If that run "
                  "stopped partway through a move, the arm may finish it when this run enables "
                  f"the motors. This run stops if anything moves more than {SETTLE_LIMIT_DEG:g} deg.")

        if a.no_return:
            # --no-return: the run ends at the last row, so there's nothing to come back to.
            home, home_label, notes = None, None, []
            end_label = f"{name} row {len(rows)}"
            print(
                f"No return: the arm will stay at {end_label}: {fmt(rows[-1])}")
        elif return_pose is None:
            # Default: save where the arm is now, so this run can come back to it.
            save_path = a.save or f"saved_pose_{time.strftime('%Y%m%d-%H%M%S')}.json"
            save_pose(save_path, current)
            print(f"Saved the current pose to {save_path}")
            home_label = "saved pose"
            end_label = "the saved pose"
            home, notes = clamp_into_limits(current)
        else:
            # --return-to: the destination is already in a file, so nothing new is saved.
            home_label = f"pose from {os.path.basename(a.return_to)}"
            end_label = f"the {home_label}"
            home, notes = clamp_into_limits(return_pose)
            print(
                f"Going back to the pose in {a.return_to}: {fmt(return_pose)}")
        for note in notes:
            print(f"Note: {note}.")
        plan = build_plan(name, rows, current, home, home_label)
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
            run_plan(robot, plan, a.speed, pause=not a.no_pause, end_label=end_label,
                     firmware=a.firmware)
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
