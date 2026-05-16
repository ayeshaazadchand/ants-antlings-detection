# 🚁 ANTS Antlings - Drone Human & Car Detection System

## Overview
A computer vision pipeline that detects humans and cars in drone/aerial images using YOLOv8, built for the ANTS Antlings Internship Technical Assessment.

## Tasks Completed
- ✅ Task 1: Dataset Understanding & Preprocessing
- ✅ Task 2: Model Training (YOLOv8 pretrained)
- ✅ Task 3: Human & Car Detection with Counting
- ✅ Task 5: Evaluation & Visualization

## Dataset
- **VisDrone2019** — real drone aerial footage
- Contains humans, cars, and other objects
- Challenging due to top-down perspective and small object sizes

## Model
- **YOLOv8n** (nano) — pretrained on COCO dataset
- Classes detected: Person (0), Car (2)
- Average inference speed: ~130ms per image

## Results
| Image | Humans | Cars |
|-------|--------|------|
| 0000072_07242 | 7 | 5 |
| 9999940_00000 | 0 | 1 |
| 9999999_00646 | 0 | 18 |
| 9999999_00843 | 0 | 5 |
| 0000048_01989 | 9 | 0 |
| 9999999_00440 | 0 | 11 |
| **Total** | **16** | **40** |

## Challenges
- Top-down aerial perspective differs from YOLOv8 training data
- Small object sizes reduce detection confidence
- Varying lighting conditions (day/night/dusk)
- Densely packed objects cause overlapping detections

## Strengths
- Fast inference (~130ms per image)
- Works across different lighting conditions
- Accurate human counting logic
- Clean bounding box visualization

## Limitations
- Pure top-down images miss humans
- Low confidence scores on small distant objects
- Pretrained model not fine-tuned on aerial data

## How to Run
```bash
pip install ultralytics opencv-python matplotlib kagglehub
python detection.py
```

## Tools Used
- YOLOv8 (Ultralytics)
- OpenCV
- Matplotlib
- VisDrone Dataset
- Google Colab

## Author
Ayesha Azad Chand
Islamic University of Technology
ANTS Antlings Internship 2026
