"""nero_first_move.py: first motion test for the NERO arm, from this Mac over CAN.

It turns only the last wrist joint (J7) by 5 degrees, then back. This move needs no
measurements: the target is the arm's own joint reading with J7 changed a little,
so the cup spins in place and every other joint stays where it is.

    python nero_first_move.py                 # dry run: connect, read, print the plan
    python nero_first_move.py --live          # really move (asks you to type "move")
    python nero_first_move.py --live --degrees 3 --speed 5

Safety, built into the code:
  * Dry run unless --live. With --live, nothing is sent until you type "move".
  * LimitedArm allows only the calls this test needs. disable() and reset() are
    blocked, because both drop the arm. move_j() only accepts a target where every
    joint but J7 is exactly where it started, and J7 is within MAX_DEGREES of its start.
  * Speed is capped at MAX_SPEED percent.
  * If another joint drifts more than DRIFT_LIMIT_DEG while J7 turns, or you press
    Ctrl+C during the motion, it calls electronic_emergency_stop(), the SDK's stop
    that lowers the arm slowly instead of dropping it.
  * At the end the arm stays enabled, holding its starting pose. Finish with your SOP.

Before running:
  * Your teammates know you're doing this. Someone is at the hardware emergency stop.
  * Nothing is in the arm's reach, including under it, and the cup's tube has slack.
  * The web UI is closed on every device: only one controller at a time.
  * Unplug the adapter's USB cable and plug it back in. On this Mac, the adapter
    only connects reliably on the first run after a replug.

Setup (same as nero_can_test.py):
  brew install libusb
  pip install -U python-can gs_usb pyusb "git+https://github.com/agilexrobotics/pyAgxArm.git"
"""
import argparse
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

J7 = 6                    # index of the last wrist joint in the 7 joint angles
DEFAULT_DEGREES = 15.0     # how far J7 turns
MAX_DEGREES = 15.0        # LimitedArm refuses anything bigger
DEFAULT_SPEED = 10        # percent of the arm's full speed
MAX_SPEED = 20            # LimitedArm refuses anything faster
ARRIVE_TOL_DEG = 1.0      # "arrived" means J7 is within this of its target
DRIFT_LIMIT_DEG = 3.0     # emergency stop if any other joint moves more than this
MOVE_TIMEOUT_S = 15.0     # a 5-degree turn at 10% takes a few seconds at most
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


def check_target(start, target):
    """Raise unless target differs from start only in J7, and by at most MAX_DEGREES."""
    if start is None:
        raise PermissionError(
            "move_j() is blocked until the starting pose is recorded")
    if len(target) != 7:
        raise PermissionError(
            f"move_j() needs 7 joint angles, got {len(target)}")
    for i, (s, t) in enumerate(zip(start, target)):
        if i != J7 and t != s:
            raise PermissionError(f"move_j() is blocked: J{i + 1} would change "
                                  f"({deg(s):.1f} -> {deg(t):.1f} deg); only J7 may move")
    if abs(deg(target[J7] - start[J7])) > MAX_DEGREES + 1e-9:
        raise PermissionError(f"move_j() is blocked: J7 would turn "
                              f"{deg(target[J7] - start[J7]):.1f} deg; the limit is {MAX_DEGREES:g}")


class LimitedArm:
    """Wraps the pyAgxArm robot and allows only what this test needs.

    Everything else, including disable(), reset(), move_l(), move_p(), and move_js(),
    raises an error here instead of reaching the arm.
    """
    ALLOWED = {"connect", "disconnect", "get_joint_angles", "get_flange_pose", "get_arm_status",
               "get_firmware", "enable", "set_normal_mode", "electronic_emergency_stop"}

    def __init__(self, robot):
        self._robot = robot
        # joint angles (rad) at the start; move_j() is measured from these
        self.start = None

    def set_speed_percent(self, percent):
        if not 0 < percent <= MAX_SPEED:
            raise PermissionError(
                f"speed {percent}% is blocked; the limit is {MAX_SPEED}%")
        return self._robot.set_speed_percent(percent)

    def move_j(self, target):
        check_target(self.start, target)
        return self._robot.move_j(list(target))

    def __getattr__(self, name):
        if name not in self.ALLOWED:
            raise PermissionError(f"{name}() is blocked in this test")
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


def wait_until_at(robot, target, start):
    """Wait for J7 to reach target, watching that no other joint moves."""
    t0 = time.monotonic()
    # motion_status still reads "done" for a moment after a new command
    time.sleep(0.3)
    j7 = None
    while time.monotonic() - t0 < MOVE_TIMEOUT_S:
        reading = robot.get_joint_angles()
        if reading is None:
            time.sleep(0.02)
            continue
        joints = list(reading.msg)
        drift = max(abs(deg(joints[i] - start[i]))
                    for i in range(7) if i != J7)
        if drift > DRIFT_LIMIT_DEG:
            robot.electronic_emergency_stop()
            raise SystemExit(f"\nAnother joint moved {drift:.1f} deg (limit {DRIFT_LIMIT_DEG:g}). "
                             "Emergency stop sent. Follow your SOP to recover.")
        j7 = deg(joints[J7])
        status = robot.get_arm_status()
        finished = status is not None and getattr(
            status.msg, "motion_status", None) == 0
        if abs(j7 - deg(target[J7])) <= ARRIVE_TOL_DEG and finished:
            return j7
        time.sleep(0.02)
    now = "no reading" if j7 is None else f"{j7:.1f} deg"
    raise SystemExit(f"\nJ7 didn't reach {deg(target[J7]):.1f} deg within {MOVE_TIMEOUT_S:g} s "
                     f"(now {now}). Nothing more was sent. The arm is still enabled: "
                     "follow your SOP.")


def run_motion(robot, start, target, speed):
    print("\n1/5 Enabling the motors (the brakes release; the arm should hold still)...")
    if not enable(robot):
        raise SystemExit(f"    Couldn't enable within {ENABLE_TIMEOUT_S:g} s. Nothing moved. "
                         "Check the arm's state with your SOP before trying again.")

    print("2/5 Switching to CAN control (normal mode)...")
    robot.set_normal_mode()
    time.sleep(1.0)
    status = wait_for(robot.get_arm_status, 1.0)
    mode = str(getattr(status.msg, "ctrl_mode", "unknown")
               ) if status else "unknown"
    code, name = status_name(status) if status else (-1, "no reading")
    print(f"    control mode: {mode}   arm status: {name}")
    if "ETHERNET" in mode.upper():
        raise SystemExit("    The arm is still under web UI (Ethernet) control, so J7 won't be "
                         "moved. Close the web UI everywhere and try again. The arm is enabled "
                         "and holding still: follow your SOP.")
    if code != 0:
        raise SystemExit(f"    Arm status is {name}, not NORMAL, so J7 won't be moved. "
                         "The arm is enabled: follow your SOP.")

    robot.set_speed_percent(speed)
    print(f"3/5 Speed set to {speed}%.")

    print(
        f"4/5 Turning J7 from {deg(start[J7]):.1f} to {deg(target[J7]):.1f} deg...")
    robot.move_j(target)
    print(f"    J7 at {wait_until_at(robot, target, start):.1f} deg")

    print(f"5/5 Turning J7 back to {deg(start[J7]):.1f} deg...")
    robot.move_j(start)
    print(f"    J7 at {wait_until_at(robot, start, start):.1f} deg")

    print("\nDone: the Mac moved the arm. It's still enabled, holding its starting pose. "
          "Finish with your SOP. This script never calls disable() or reset(), because "
          "both drop the arm.")


def main():
    p = argparse.ArgumentParser(
        description="Turn the NERO's last wrist joint a few degrees and back.")
    p.add_argument("--live", action="store_true",
                   help="really move the arm (default: dry run)")
    p.add_argument("--degrees", type=float, default=DEFAULT_DEGREES,
                   help=f"how far J7 turns, up to {MAX_DEGREES:g} (default {DEFAULT_DEGREES:g})")
    p.add_argument("--speed", type=int, default=DEFAULT_SPEED,
                   help=f"percent of full speed, up to {MAX_SPEED} (default {DEFAULT_SPEED})")
    p.add_argument("--firmware", default="v121", choices=sorted(FIRMWARE),
                   help="the arm's firmware (default v121, which nero_can_test.py reported)")
    p.add_argument("--adapter", type=int, default=0,
                   help="which candleLight adapter (default 0)")
    a = p.parse_args()
    if not 0 < abs(a.degrees) <= MAX_DEGREES:
        p.error(
            f"--degrees must be between -{MAX_DEGREES:g} and {MAX_DEGREES:g}, and not 0")
    if not 0 < a.speed <= MAX_SPEED:
        p.error(f"--speed must be between 1 and {MAX_SPEED}")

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
        start = list(robot.get_joint_angles().msg)
        status = wait_for(robot.get_arm_status, 2.0)
        if status is None:
            raise SystemExit("No arm status received, so nothing was sent.")
        code, name = status_name(status)
        print("Connected. Joint angles (deg): "
              + "  ".join(f"J{i + 1}={deg(v):.1f}" for i, v in enumerate(start)))
        print(
            f"Arm status: {name}   control mode: {getattr(status.msg, 'ctrl_mode', 'unknown')}")
        if code not in OK_BEFORE_ENABLE:
            raise SystemExit(f"Arm status is {name}, so nothing was sent. Sort it out with your "
                             "SOP first.")

        target = list(start)
        target[J7] = start[J7] + math.radians(a.degrees)
        print(f"\nPlan: enable, switch to CAN control, set speed {a.speed}%, turn J7 from "
              f"{deg(start[J7]):.1f} to {deg(target[J7]):.1f} deg, then back. J1-J6 stay put.")
        if not a.live:
            print("Dry run: nothing was sent to the arm. Add --live to move it.")
            return

        print("\nCheck: teammates told, someone at the emergency stop, nothing in reach, "
              "web UI closed.")
        if input('Type "move" and press Enter to start (anything else cancels): ').strip() != "move":
            print("Cancelled. Nothing was sent to the arm.")
            return

        robot.start = start  # move_j() targets are checked against this pose
        try:
            run_motion(robot, start, target, a.speed)
        except KeyboardInterrupt:
            robot.electronic_emergency_stop()
            raise SystemExit("\nCtrl+C: emergency stop sent (the arm lowers slowly). "
                             "Follow your SOP to recover.")
    finally:
        close_arm(robot)


if __name__ == "__main__":
    try:
        main()
    finally:
        release_adapters()  # leave the adapter switched off, even after an error
