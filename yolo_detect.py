"""webcam_detect.py: object detection on a webcam with YOLO26 nano.

    python webcam_detect.py --list              # find each camera's number
    python webcam_detect.py --camera 1          # use the external camera
    python webcam_detect.py --camera 0 --mirror # built-in camera, mirrored like FaceTime

Keys: f mirrors the view, q quits.
The first run downloads yolo26n.pt (a few MB), so it needs internet once.
It recognizes the 80 COCO object types: person, cup, bottle, cell phone, book, ...
"""
import argparse
import time

import cv2
from ultralytics import YOLO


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


def main():
    p = argparse.ArgumentParser(
        description="YOLO26 nano object detection on a webcam.")
    p.add_argument("--list", action="store_true",
                   help="list camera numbers and exit")
    p.add_argument("--camera", type=int, default=0,
                   help="camera number (default 0); see --list")
    p.add_argument("--mirror", action="store_true",
                   help="start mirrored, like FaceTime")
    p.add_argument("--width", type=int, default=1280,
                   help="requested width (default 1280)")
    p.add_argument("--height", type=int, default=720,
                   help="requested height (default 720)")
    p.add_argument("--imgsz", type=int, default=640,
                   help="YOLO input size; 320 is faster")
    a = p.parse_args()

    if a.list:
        list_cameras(5, a.width, a.height)
        return

    model = YOLO("yolo26n.pt")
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

    mirror = a.mirror
    fails = 0
    last = time.time()
    window = f"Object detection: camera {a.camera}"

    while True:
        ok, frame = cap.read()
        if not ok:
            fails += 1
            if fails > 50:
                raise SystemExit(
                    "The camera stopped sending frames. Was it unplugged?")
            continue
        fails = 0

        if mirror:
            # Fine here because nothing uses the coordinates yet. Later, when an arm
            # reads the positions, mirror only the picture you look at.
            frame = cv2.flip(frame, 1)

        results = model.predict(frame, imgsz=a.imgsz, conf=0.4, verbose=False)
        annotated = results[0].plot()   # draws boxes, names, and confidences

        now = time.time()
        fps = 1.0 / max(now - last, 1e-6)
        last = now
        cv2.putText(annotated, f"{fps:.0f} fps   f: mirror   q: quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow(window, annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("f"):
            mirror = not mirror

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
