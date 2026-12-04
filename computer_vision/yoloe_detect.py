"""yoloe_detect.py: object detection with YOLOE-26, two ways.

--find: name what to look for. YOLOE finds every object that matches and labels
        each one with its name, a box, and an outline. Your words are turned into
        a search target once, at startup, so naming objects doesn't slow down
        each frame.
--all:  normal object detection. No names to type: a separate "prompt-free" model
        detects anything from its built-in list of about 4,600 object types.

    python yoloe_detect.py --list                              # find each camera's number
    python yoloe_detect.py --camera 1 --all                    # everything it knows
    python yoloe_detect.py --camera 1 --find glass             # every glass in view
    python yoloe_detect.py --camera 1 --find glass "water bottle" pen
    python yoloe_detect.py --camera 0 --mirror --find mug
    python yoloe_detect.py --camera 1 --all --rotate 270 --enhance   # sideways, dark camera

Keys: r rotates 90 degrees, e turns enhance on or off, f mirrors the view, q quits.
The first run of each mode needs internet to download its model. The first --find
run also downloads a text model (about 250 MB) that turns your words into a
search target; --all doesn't need it.
"""
import argparse
import math
import time

import cv2
import numpy as np
from ultralytics import YOLOE

# Degrees clockwise -> OpenCV rotation code.
ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}
TARGET_BRIGHTNESS = 0.45  # 0 is black, 1 is white; most good photos average near here


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    # A request, not a promise: the camera picks the nearest size it supports.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def first_frame(cap, tries=30):
    """The first few reads can fail while a camera starts up."""
    for _ in range(tries):
        ok, frame = cap.read()
        if ok:
            return frame
        time.sleep(0.05)
    return None


def list_cameras(max_index, width, height):
    print(
        f"Checking camera numbers 0 to {max_index}. Each camera's light may blink.")
    print("OpenCV may print warnings for numbers with no camera; those are harmless.")
    found = False
    for i in range(max_index + 1):
        cap = open_camera(i, width, height)
        if cap is None:
            continue
        frame = first_frame(cap)
        cap.release()
        if frame is None:
            print(f"  camera {i}: opens, but sends no picture")
        else:
            h, w = frame.shape[:2]
            print(f"  camera {i}: {w}x{h}")
            found = True
    if not found:
        print("  No cameras found. Check the cable and the camera permission.")


def rotate(frame, degrees):
    """Turn the picture clockwise by 0, 90, 180, or 270 degrees."""
    code = ROTATIONS[degrees % 360]
    return frame if code is None else cv2.rotate(frame, code)


def enhance(frame):
    """Remove a color tint and brighten a dark picture, in software.

    1. Color: assume the scene averages out to gray ("gray world"), so scale the
       blue, green, and red channels until their averages match. This removes a
       yellow or blue cast.
    2. Brightness: apply a gamma curve that lifts dark and middle tones toward
       TARGET_BRIGHTNESS. Pure white and black stay where they are, so it
       brightens without washing everything out. It never darkens a picture.
    """
    means = cv2.mean(frame)[:3]
    gray = sum(means) / 3.0
    channels = [cv2.convertScaleAbs(ch, alpha=gray / max(m, 1.0))
                for ch, m in zip(cv2.split(frame), means)]
    balanced = cv2.merge(channels)

    brightness = cv2.mean(cv2.cvtColor(
        balanced, cv2.COLOR_BGR2GRAY))[0] / 255.0
    if brightness <= 0.0 or brightness >= TARGET_BRIGHTNESS:
        return balanced
    gamma = max(math.log(TARGET_BRIGHTNESS) /
                math.log(brightness), 0.4)  # < 1 brightens
    table = (255.0 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    return cv2.LUT(balanced, table)


def main():
    p = argparse.ArgumentParser(
        description="YOLOE-26 object detection on a camera.")
    p.add_argument("--list", action="store_true",
                   help="list camera numbers and exit")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--find", nargs="+", metavar="NAME",
                      help='what to look for, e.g. --find glass "water bottle"')
    mode.add_argument("--all", action="store_true",
                      help="normal object detection: everything from YOLOE's built-in list")
    p.add_argument("--camera", type=int, default=0,
                   help="camera number (default 0); see --list")
    p.add_argument("--mirror", action="store_true",
                   help="start mirrored, like FaceTime")
    p.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                   help="turn the picture clockwise, for a camera mounted on its side")
    p.add_argument("--enhance", action="store_true",
                   help="fix a color tint and brighten a dark camera (software only)")
    p.add_argument("--width", type=int, default=1280,
                   help="requested width (default 1280)")
    p.add_argument("--height", type=int, default=720,
                   help="requested height (default 720)")
    p.add_argument("--model", default=None,
                   help="default yoloe-26n-seg.pt for --find, yoloe-26n-seg-pf.pt for --all; "
                        "use the s versions (yoloe-26s-seg.pt, yoloe-26s-seg-pf.pt) to find more")
    p.add_argument("--imgsz", type=int, default=640,
                   help="model input size; 320 is faster")
    p.add_argument("--conf", type=float, default=0.25,
                   help="lowest confidence to show (default 0.25); raise it if you see false hits")
    p.add_argument("--device", default=None,
                   help="e.g. cpu or mps; default lets Ultralytics pick")
    a = p.parse_args()

    if a.list:
        list_cameras(5, a.width, a.height)
        return
    if not a.find and not a.all:
        p.error('use --all for normal detection, or --find NAME to look for something')

    if a.all:
        # The prompt-free model ("-pf") has its own list of object types: no names needed.
        model = YOLOE(a.model or "yoloe-26n-seg-pf.pt")
        print("Looking for: everything on YOLOE's built-in list")
    else:
        model = YOLOE(a.model or "yoloe-26n-seg.pt")
        model.set_classes(a.find)  # words -> search target, once
        print("Looking for:", ", ".join(a.find))

    cap = open_camera(a.camera, a.width, a.height)
    if cap is None:
        raise SystemExit(
            f"Can't open camera {a.camera}. Run with --list to see which numbers work.")
    frame = first_frame(cap)
    if frame is None:
        raise SystemExit(f"Camera {a.camera} opened but sent no picture. Allow camera access for "
                         "your terminal app in System Settings > Privacy & Security > Camera.")
    h, w = frame.shape[:2]
    print(
        f"Using camera {a.camera} at {w}x{h}. Press q in the window to quit.")

    extra = {"device": a.device} if a.device else {}
    mirror, rotation, enhancing = a.mirror, a.rotate, a.enhance
    fails = 0
    last = time.time()
    window = f"YOLOE: camera {a.camera}"

    while True:
        ok, frame = cap.read()
        if not ok:
            fails += 1
            if fails > 50:
                raise SystemExit(
                    "The camera stopped sending frames. Was it unplugged?")
            continue
        fails = 0

        # Fix the picture first, so the model sees the upright, brightened version.
        frame = rotate(frame, rotation)
        if enhancing:
            frame = enhance(frame)
        if mirror:
            frame = cv2.flip(frame, 1)  # flip left-right, like FaceTime

        result = model.predict(frame, imgsz=a.imgsz,
                               conf=a.conf, verbose=False, **extra)[0]
        view = result.plot()  # names, boxes, outlines, confidences
        count = len(result.boxes) if result.boxes is not None else 0

        now = time.time()
        fps = 1.0 / max(now - last, 1e-6)
        last = now
        status = f"{count} found   {fps:.1f} fps   rotate {rotation}   enhance {'on' if enhancing else 'off'}"
        cv2.putText(view, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(view, "r: rotate   e: enhance   f: mirror   q: quit", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow(window, view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("f"):
            mirror = not mirror
        if key == ord("r"):
            rotation = (rotation + 90) % 360
        if key == ord("e"):
            enhance_on = None  # placeholder removed below
            enhancing = not enhancing

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
