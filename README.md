# Intelligent Traffic Management System 🚦

## 🚦 Live Demo

**Try the live application here:**

[Launch Intelligent Traffic Management System](https://intelligent-traffic-management-system-mmrfjnzjft8qco8bvk3sb2.streamlit.app/)

## Overview
The Intelligent Traffic Management System is a computer vision-based project designed to detect vehicles from video input and support intelligent traffic signal management.

The system uses YOLOv8 for object detection and OpenCV for video processing.

## Features
- Real-time vehicle detection from video input.
- YOLOv8-based object detection.
- Video processing using OpenCV.
- Traffic signal management logic.
- Modular Python implementation.

## Technologies Used
- Python
- YOLOv8
- OpenCV
- Ultralytics
- Computer Vision

## Project Structure

```text
Intelligent-Traffic-Management-System/
│
├── Detector.py
├── Main.py
├── Signal_logic.py
├── Requirements.txt
├── .gitignore
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/LENIN05-F/Intelligent-traffic-management-system.git
```

2. Navigate to the project folder:

```bash
cd Intelligent-traffic-management-system
```

3. Install dependencies:

```bash
pip install -r Requirements.txt
```

4. Download the YOLOv8s model and place `yolov8s.pt` in the project folder.

5. Place your input video as `traffic.mp4` in the project folder.

6. Run the project:

```bash
python Main.py
```

## Future Improvements
- Improved vehicle detection accuracy.
- Motorcycle detection improvements.
- Traffic density analysis.
- Adaptive traffic signal optimization.
- Real-time camera integration.
- Identification of ambulance seperately

## Author
LENIN05-F

GitHub: https://github.com/LENIN05-F
