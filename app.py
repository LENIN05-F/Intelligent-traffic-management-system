import streamlit as st
import cv2
import os
import tempfile
from ultralytics import YOLO
import subprocess
import imageio_ffmpeg

# Page configuration
st.set_page_config(
    page_title="Intelligent Traffic Management System",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Intelligent Traffic Management System")
st.write("YOLOv8-powered vehicle detection and smart traffic signal management.")

# Load YOLO model
@st.cache_resource
def load_model():
    return YOLO("yolov8s.pt")

model = load_model()

# Vehicle classes
vehicle_classes = [2, 3, 5, 7]

# Video source selection
st.subheader("Select Video Source")

source = st.radio(
    "Choose your video:",
    ["Upload Video", "Demo Video"]
)

video_path = None

if source == "Upload Video":

    uploaded_file = st.file_uploader(
        "Upload a traffic video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp_video:

            temp_video.write(uploaded_file.read())
            video_path = temp_video.name

else:

    if os.path.exists("traffic.mp4"):
        video_path = "traffic.mp4"
        st.success("Demo video loaded successfully.")
    else:
        st.error("traffic.mp4 not found in the project folder.")

# Process video
if video_path:

    if st.button("Start Traffic Analysis"):

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            st.error("Cannot open video.")
        else:

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            fps = cap.get(cv2.CAP_PROP_FPS)

            if fps <= 0:
                fps = 25

            output_path = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            ).name

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            out = cv2.VideoWriter(
                output_path,
                fourcc,
                fps,
                (width, height)
            )

            progress = st.progress(0)
            status = st.empty()

            vehicle_display = st.empty()
            signal_display = st.empty()

            frame_count = 0

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                # YOLOv8 detection
                results = model(frame, conf=0.15, verbose=False)

                vehicle_count = 0

                for box in results[0].boxes:

                    cls = int(box.cls[0])

                    if cls in vehicle_classes:

                        vehicle_count += 1

                        x1, y1, x2, y2 = map(
                            int, box.xyxy[0]
                        )

                        label = results[0].names[cls]

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                        cv2.putText(
                            frame,
                            label,
                            (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 255),
                            2
                        )

                # Original traffic signal logic
                if vehicle_count < 10:
                    green_time = 10

                elif vehicle_count < 20:
                    green_time = 20

                else:
                    green_time = 30

                # Display vehicle count
                cv2.putText(
                    frame,
                    f"Vehicles: {vehicle_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                # Display green signal time
                cv2.putText(
                    frame,
                    f"Green Time: {green_time}s",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2
                )

                out.write(frame)

                frame_count += 1

                if total_frames > 0:
                    progress.progress(
                        min(frame_count / total_frames, 1.0)
                    )

                status.write(
                    f"Processing frame {frame_count}/{total_frames}"
                )

                vehicle_display.metric(
                    "Vehicles Detected",
                    vehicle_count
                )

                signal_display.metric(
                    "Recommended Green Signal",
                    f"{green_time} seconds"
                )

            cap.release()
            out.release()

            progress.progress(1.0)

            status.success("Traffic analysis completed!")

            # Display processed video
            st.subheader("Processed Traffic Video")

            # Convert video to browser-compatible H.264
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

            converted_path = output_path.replace(".mp4", "_converted.mp4")

            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i", output_path,
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    "-an",
                    converted_path
                ],
                check=True,
                capture_output=True
            )

            with open(converted_path, "rb") as video_file:
                video_bytes = video_file.read()

            os.remove(output_path)
            os.remove(converted_path)

            st.video(video_bytes, format="video/mp4")

            st.download_button(
                "Download Processed Video",
                data=video_bytes,
                file_name="traffic_analysis.mp4",
                mime="video/mp4"
            )

            # Clean up uploaded temporary video
            if source == "Upload Video" and video_path:
                if os.path.exists(video_path):
                    os.remove(video_path)