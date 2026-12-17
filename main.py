import cv2
from ultralytics import YOLO
 
 
model = YOLO("yolov8s.pt")

# Vehicle classes (COCO dataset)
# 2=car, 3=motorcycle, 5=bus, 7=truck
vehicle_classes = [2, 3, 5, 7]

# Open video
cap = cv2.VideoCapture("traffic.mp4")

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    # Run detection (lower confidence for bikes)
    results = model(frame, conf=0.15)

    vehicle_count = 0

    for box in results[0].boxes:
        cls = int(box.cls[0])

        if cls in vehicle_classes:
            vehicle_count += 1

            # Draw bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = results[0].names[cls]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    # Smart signal logic
    if vehicle_count < 10:
        green_time = 10
    elif vehicle_count < 20:
        green_time = 20
    else:
        green_time = 30

    # Display info
    cv2.putText(frame, f"Vehicles: {vehicle_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f"Green Time: {green_time}s", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Show output
    cv2.imshow("Traffic Management System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()