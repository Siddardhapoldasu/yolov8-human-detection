"""Detect and count people in an image using YOLOv8."""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="Path to the input image")
    parser.add_argument("--output", default="output.jpg", help="Output image path")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold (0 to 1)")
    args = parser.parse_args()

    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    image_path = args.image or input("Enter image path: ").strip().strip('"')
    frame = cv2.imread(image_path)
    if frame is None:
        raise SystemExit(f"Error: Cannot read image: {image_path}")

    model = YOLO("yolov8n.pt")
    result = model.predict(frame, classes=[0], conf=args.conf, verbose=False)[0]
    count = len(result.boxes)

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        confidence = float(box.conf[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Person {confidence:.0%}", (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.putText(frame, f"Humans Detected: {count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), frame):
        raise SystemExit(f"Error: Cannot save output to {output}")
    print(f"Total Humans Detected: {count}")
    print(f"Saved: {output}")
    cv2.imshow("Human Detection", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
