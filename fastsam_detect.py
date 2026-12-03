"""fastsam_detect.py: detect every object a camera sees, with FastSAM.

YOLO26 names 80 everyday object types. FastSAM finds objects of any kind, but labels
them all "object": it draws a box and an outline (mask) around each one.

    python fastsam_detect.py --list                        # find each camera's number
    python fastsam_detect.py --camera 1                    # use the external camera
    python fastsam_detect.py --camera 0 --mirror           # built-in camera, mirrored
    python fastsam_detect.py --camera 1 --text "a glass"   # keep the mask that best matches

Keys: f mirrors the view, q quits.
The first run downloads FastSAM-s.pt, so it needs internet once.
"""
import argparse
import time

import cv2
from ultralytics import FastSAM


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


def keep_indices(boxes_xyxy, width, height, min_frac, max_frac):
    """Indices of masks whose box covers between min_frac and max_frac of the image.

    Everything mode also outlines the table, the wall, and specks of noise. Very large
    and very small regions are almost never the objects you want.
    """
    image_area = float(width * height)
    keep = []
    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
        frac = max(x2 - x1, 0) * max(y2 - y1, 0) / image_area
        if min_frac <= frac <= max_frac:
            keep.append(i)
    return keep


def main():
    p = argparse.ArgumentParser(
        description="FastSAM object detection on a camera.")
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
    p.add_argument("--model", default="FastSAM-s.pt",
                   help="FastSAM-s.pt (fast) or FastSAM-x.pt")
    p.add_argument("--imgsz", type=int, default=640,
                   help="model input size; 320 is faster")
    p.add_argument("--device", default=None,
                   help="e.g. cpu or mps; default lets Ultralytics pick")
    p.add_argument("--text", default=None,
                   help='keep only the mask matching words, e.g. "a glass"')
    p.add_argument("--min-area", type=float, default=0.002,
                   help="smallest mask, fraction of image")
    p.add_argument("--max-area", type=float, default=0.30,
                   help="largest mask, fraction of image")
    a = p.parse_args()

    if a.list:
        list_cameras(5, a.width, a.height)
        return

    model = FastSAM(a.model)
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

    extra = {"texts": a.text} if a.text else {}
    if a.device:
        extra["device"] = a.device
    mirror = a.mirror
    fails = 0
    last = time.time()
    window = f"FastSAM: camera {a.camera}"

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
            frame = cv2.flip(frame, 1)  # flip left-right, like FaceTime

        result = model(frame, imgsz=a.imgsz, conf=0.4,
                       iou=0.9, verbose=False, **extra)[0]
        h, w = frame.shape[:2]
        boxes = result.boxes.xyxy.tolist() if result.boxes is not None else []
        keep = keep_indices(boxes, w, h, a.min_area, a.max_area)

        if keep:
            # Boxes, outlines, and confidences; one color per object.
            view = result[keep].plot(color_mode="instance")
        else:
            view = frame.copy()

        now = time.time()
        fps = 1.0 / max(now - last, 1e-6)
        last = now
        cv2.putText(view, f"{len(keep)} objects   {fps:.1f} fps   f: mirror   q: quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow(window, view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("f"):
            mirror = not mirror

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
