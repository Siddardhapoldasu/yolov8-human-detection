"""Real-time webcam human detection and counting using YOLOv8."""
import argparse
import time

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold (0 to 1)")
    args = parser.parse_args()

    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"Error: Cannot open camera {args.camera}")

    previous = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Error: Cannot read camera frame")
                break

            result = model.predict(frame, classes=[0], conf=args.conf, verbose=False)[0]
            count = len(result.boxes)

            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Person {confidence:.0%}", (x1, max(15, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            now = time.perf_counter()
            fps = 1 / max(now - previous, 1e-9)
            previous = now
            cv2.putText(frame, f"Humans: {count} | FPS: {fps:.1f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("YOLOv8 Human Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
