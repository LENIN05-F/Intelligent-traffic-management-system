from ultralytics import YOLO

model = YOLO("yolov8x.pt")

def detect_vehicles(frame):
    results = model(frame, conf=0.15)
    return results