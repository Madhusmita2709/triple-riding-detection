# Triple Riding Detection System
### Implemented by: Madhusmita Sahu
### B.Tech IT (AI/ML), NIST University | CGPA: 8.5
### Submitted to: Dr. Chinmaya | IISER Research Internship

---

## Problem Statement
Detect triple riding traffic violations — identifying motorcycles with 3 or more persons riding — using computer vision and deep learning.

---

## Approach

### Why YOLOv8 (not Haar Cascade)?
My Face Detection project used Haar Cascade which works well for detecting one type of object in controlled settings. However, triple riding detection requires:
- Detecting multiple object classes simultaneously (person + motorcycle)
- Processing real-world traffic video in near real-time
- Handling different angles, lighting, and scales

YOLOv8 handles all of these efficiently in a single forward pass.

---

## Tools and Libraries

| Tool | Purpose |
|------|---------|
| YOLOv8n (Ultralytics) | Object detection — persons and motorcycles |
| OpenCV (cv2) | Video reading, drawing boxes, saving output |
| Python 3 | Main programming language |
| Jupyter Notebook | Development environment |

---

## Model Details

- **Model:** YOLOv8n (nano) — pretrained on COCO dataset
- **Model size:** ~6MB, 3.2 million parameters
- **Dataset:** COCO (Common Objects in Context) — 80 classes
- **Relevant classes used:**
  - Class 0 → Person
  - Class 3 → Motorcycle
- **Confidence threshold:** 0.4 (40%)
- **Inference speed:** ~237ms per frame

---

## How It Works — Step by Step

### Step 1: Load Model and Video
```python
from ultralytics import YOLO
import cv2

model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture('video.mp4')
```

### Step 2: Detect Objects in Each Frame
YOLO scans every frame and returns bounding boxes for all detected persons and motorcycles with confidence scores.

### Step 3: Check Who is On Which Motorcycle
```python
def is_person_on_motorcycle(person_box, moto_box):
    person_center_x = (person_box[0] + person_box[2]) / 2
    person_center_y = (person_box[1] + person_box[3]) / 2
    if (moto_box[0] < person_center_x < moto_box[2] and
        moto_box[1] < person_center_y < moto_box[3]):
        return True
    return False
```
The center point of each detected person is checked against each motorcycle's bounding box. If the center falls inside the motorcycle box, that person is counted as riding it.

### Step 4: Classify Violation
- Count >= 3 persons on one motorcycle → **VIOLATION** (Red box)
- Count < 3 persons on one motorcycle → **OK** (Green box)

### Step 5: Save Output Video
Output video includes:
- Red bounding boxes with "VIOLATION! X persons" text
- Green bounding boxes with "OK: X persons" text
- Live counter showing frame number and total violations

---

## Results

| Metric | Value |
|--------|-------|
| Video resolution | 3840 x 2160 (4K) |
| Total frames processed | 632 |
| FPS | 60 |
| Violation frames detected | 108 |
| Violation percentage | 17.1% |
| Inference speed | ~237ms per frame |

---

## Project Structure

```
triple_riding_detection/
    ├── triple_riding_detection.ipynb   ← Main Jupyter Notebook
    ├── yolov8n.pt                      ← Pretrained YOLO model
    ├── video.mp4                       ← Input video
    ├── output_final.mp4                ← Output video with violations marked
    └── README.md                       ← This file
```

---

## How to Run

1. Install dependencies:
```
pip install ultralytics opencv-python
```

2. Place input video in the same folder

3. Open `triple_riding_detection.ipynb` in Jupyter Notebook

4. Run all cells in order (Cell 1 to Cell 6)

5. Output video will be saved as `output_final.mp4`

---

## Limitations and Future Improvements

| Limitation | Future Improvement |
|------------|-------------------|
| Center point overlap method is basic | Use IoU-based overlap for better accuracy |
| Single video tested | Test on live CCTV traffic footage |
| No number plate detection | Add OCR for number plate recognition |
| Side angle video only | Train custom model for front/top angle detection |
| No alert system | Add real-time SMS/email alert for violations |

---

## Key Concepts Used

- **Object Detection:** Identifying and localizing objects in images
- **Bounding Box:** Rectangle coordinates [x1, y1, x2, y2] around detected object
- **Confidence Score:** YOLO's certainty about a detection (0 to 1)
- **Transfer Learning:** Using YOLOv8 pretrained weights instead of training from scratch
- **Spatial Association:** Checking if person's center falls inside motorcycle box

---

*Submitted as part of IISER Research Internship application in AI/ML*
*Contact: sahumadhusmita754@gmail.com | +91-9348338311*
