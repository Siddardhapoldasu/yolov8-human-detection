# YOLOv8 Human Detection and Counting

A Python computer vision project that detects and counts people in images and live webcam video using YOLOv8 and OpenCV.

## Features

- Real-time webcam human detection
- Human counting in still images
- Bounding boxes and confidence percentages
- Live FPS display in webcam mode
- Adjustable confidence threshold
- Save annotated image results

## Architecture

![YOLOv8 human detection architecture](docs/architecture.svg)

The diagram shows how an input image or webcam frame is processed, how person detections are filtered and counted, and how the annotated result is displayed. It is an architecture illustration, not a screenshot from a test run.

## How it works

```text
Input image / webcam
        |
        v
OpenCV frame capture
        |
        v
YOLOv8 nano inference
        |
        v
Filter person class (COCO class 0)
        |
        v
Draw bounding boxes and display count
```

## Requirements

- Python 3.10 or newer
- Ultralytics YOLOv8
- OpenCV
- Webcam for live detection

## Installation

```bash
git clone https://github.com/Siddardhapoldasu/yolov8-human-detection.git
cd yolov8-human-detection
python -m pip install -r requirements.txt
```

The pretrained `yolov8n.pt` model is downloaded automatically on the first run if it is not already available.

## Run the project

### Webcam detection

```bash
python yolo.py
```

Press **Q** to quit. To select another camera:

```bash
python yolo.py --camera 1
```

### Image detection

```bash
python image_count.py test.jpg
```

The script displays the annotated image, prints the human count, and saves it as `output.jpg` by default.

To choose the output file or confidence threshold:

```bash
python image_count.py test.jpg --output results/detection.jpg --conf 0.6
```

## Project structure

```text
yolov8-human-detection/
├── yolo.py             # Live webcam detection
├── image_count.py      # Image detection and counting
├── requirements.txt    # Python dependencies
├── .gitignore          # Local and generated files
├── docs/
│   └── architecture.svg
└── README.md
```

## Counting logic

The model detects objects belonging to the COCO person class (ID 0). The scripts count the detections that pass the confidence threshold in each image or video frame.

This is a **frame-wise count**, not unique-person tracking. The same person can appear in multiple consecutive frames. FPS depends on the hardware and inference speed.

## Troubleshooting

- If the camera cannot open, try `--camera 1` or close other applications using the webcam.
- If an image cannot be read, provide its correct path.
- Use `opencv-python`, not the headless variant, for the display windows.
