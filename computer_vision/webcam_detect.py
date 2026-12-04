"""webcam_detect.py: object detection on your MacBook webcam with YOLO26 nano.

Setup, once:
    python3 -m venv .venv
    source .venv/bin/activate
    pip install ultralytics

Run:
    python webcam_detect.py        # q quits, f mirrors the view

The first run downloads yolo26n.pt (a few MB), so it needs internet once.
It recognizes the 80 COCO object types: person, cup, bottle, cell phone, book, ...
"""
import time

import cv2
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
cap = cv2.VideoCapture(2)
if not cap.isOpened():
    raise SystemExit("Can't open the webcam. Allow camera access for your terminal app in "
                     "System Settings > Privacy & Security > Camera, then try again.")

mirror = True   # flip like FaceTime
fails = 0
last = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        fails += 1          # the first few reads can fail while the camera starts
        if fails > 50:
            raise SystemExit("The webcam stopped sending frames.")
        continue
    fails = 0

    if mirror:
        # Fine here because nothing uses the coordinates yet. Later, when an arm
        # reads the positions, mirror only the picture you look at.
        frame = cv2.flip(frame, 1)

    results = model.predict(frame, imgsz=640, conf=0.4, verbose=False)
    annotated = results[0].plot()   # draws boxes, names, and confidences

    now = time.time()
    fps = 1.0 / max(now - last, 1e-6)
    last = now
    cv2.putText(annotated, f"{fps:.0f} fps   f: mirror   q: quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Webcam object detection", annotated)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("f"):
        mirror = not mirror

cap.release()
cv2.destroyAllWindows()
