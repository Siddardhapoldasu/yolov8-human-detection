import cv2
from ultralytics import YOLO
from PIL import Image
import numpy as np


image_path = r"C:\drone image\test.jpg"

# Load image using PIL instead of cv2
image = Image.open(image_path)
frame = np.array(image)
frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

results = model(frame, verbose=False)

human_count = 0

for r in results:
    for box in r.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        if class_id == 0 and confidence > 0.3:
            human_count += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

cv2.putText(frame, f"Humans in Image: {human_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2)

cv2.imshow("Human Count from Image", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()

print(f"Total Humans Detected: {human_count}")
