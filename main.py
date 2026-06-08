import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from ultralytics import YOLO

# -----------------------------
# 1. Paths
# -----------------------------

VIDEO_PATH = "videos/people.mp4"
OUTPUT_VIDEO_PATH = "output_video.mp4"
CSV_PATH = "trajectories.csv"
RAW_PLOT_PATH = "trajectory_plot.png"
KALMAN_PLOT_PATH = "kalman_trajectory_plot.png"

# -----------------------------
# 2. Load YOLO model
# -----------------------------

model = YOLO("yolo11n.pt")

# -----------------------------
# 3. Kalman filter function
# -----------------------------

def apply_kalman_filter(points):
    """
    Applies a simple Kalman filter to smooth 2D trajectory points.
    State: [x, y, vx, vy]
    Measurement: [x, y]
    """

    if len(points) < 2:
        return points

    kalman = cv2.KalmanFilter(4, 2)

    kalman.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ], np.float32)

    kalman.transitionMatrix = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], np.float32)

    kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
    kalman.errorCovPost = np.eye(4, dtype=np.float32)

    first_x, first_y = points[0]

    kalman.statePost = np.array([
        [np.float32(first_x)],
        [np.float32(first_y)],
        [0],
        [0]
    ], np.float32)

    smoothed_points = []

    for x, y in points:
        measurement = np.array([
            [np.float32(x)],
            [np.float32(y)]
        ])

        kalman.predict()
        corrected = kalman.correct(measurement)

        smoothed_x = int(corrected[0, 0])
        smoothed_y = int(corrected[1, 0])

        smoothed_points.append((smoothed_x, smoothed_y))

    return smoothed_points


# -----------------------------
# 4. Open video
# -----------------------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

# -----------------------------
# 5. Storage
# -----------------------------

track_history = defaultdict(list)
trajectory_rows = []

frame_number = 0

# -----------------------------
# 6. Process video
# -----------------------------

while True:
    success, frame = cap.read()

    if not success:
        break

    frame_number += 1

    results = model.track(
        frame,
        persist=True,
        classes=[0],           # class 0 = person
        tracker="bytetrack.yaml",
        conf=0.5,
        verbose=False
    )

    annotated_frame = frame.copy()

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            track_history[track_id].append((center_x, center_y))

            trajectory_rows.append({
                "frame": frame_number,
                "track_id": track_id,
                "x_center": center_x,
                "y_center": center_y
            })

            cv2.rectangle(
                annotated_frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"ID {track_id}",
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            points = track_history[track_id]

            for i in range(1, len(points)):
                cv2.line(
                    annotated_frame,
                    points[i - 1],
                    points[i],
                    (0, 0, 255),
                    2
                )

    out.write(annotated_frame)

# -----------------------------
# 7. Save video and CSV
# -----------------------------

cap.release()
out.release()

df = pd.DataFrame(trajectory_rows)

if df.empty:
    print("No trajectories detected.")
    exit()

MIN_TRAJECTORY_LENGTH = 10

valid_ids = []

for track_id in sorted(df["track_id"].unique()):
    person_data = df[df["track_id"] == track_id]

    if len(person_data) >= MIN_TRAJECTORY_LENGTH:
        valid_ids.append(track_id)

id_mapping = {
    old_id: new_id + 1
    for new_id, old_id in enumerate(valid_ids)
}

df["person_id"] = df["track_id"].map(id_mapping)
df = df.dropna(subset=["person_id"])
df["person_id"] = df["person_id"].astype(int)

df.to_csv(CSV_PATH, index=False)

print("Processing finished.")
print(f"Output video saved as: {OUTPUT_VIDEO_PATH}")
print(f"Trajectories saved as: {CSV_PATH}")

print("\nOriginal tracker IDs:")
print(valid_ids)

print("\nPerson mapping:")
print(id_mapping)

print(f"\nTotal persons: {len(valid_ids)}")
# -----------------------------
# 8. Person movement summary
# -----------------------------

summary_rows = []

print("\nPerson movement summary:")

for person_id in sorted(df["person_id"].unique()):
    person_data = df[df["person_id"] == person_id].sort_values("frame")

    first_frame = person_data["frame"].min()
    last_frame = person_data["frame"].max()

    start_time = first_frame / fps
    end_time = last_frame / fps
    duration = end_time - start_time

    points = list(zip(
        person_data["x_center"].values,
        person_data["y_center"].values
    ))

    total_distance = 0

    for i in range(1, len(points)):
        x1, y1 = points[i - 1]
        x2, y2 = points[i]

        distance = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        total_distance += distance

    average_speed = total_distance / duration if duration > 0 else 0

    summary_rows.append({
        "person_id": person_id,
        "start_time_s": round(start_time, 2),
        "end_time_s": round(end_time, 2),
        "duration_s": round(duration, 2),
        "total_distance_px": round(total_distance, 2),
        "average_speed_px_per_s": round(average_speed, 2)
    })

    print(
        f"Person {person_id}: "
        f"{start_time:.2f}s - {end_time:.2f}s | "
        f"duration: {duration:.2f}s | "
        f"distance: {total_distance:.2f}px | "
        f"avg speed: {average_speed:.2f}px/s"
    )

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv("person_summary.csv", index=False)

print("\nPerson summary saved as: person_summary.csv")

# -----------------------------
# 9. Plot raw trajectories
# -----------------------------

plt.figure(figsize=(10, 6))

for person_id in sorted(df["person_id"].unique()):
    person_data = df[df["person_id"] == person_id]

    raw_points = list(zip(
        person_data["x_center"].values,
        person_data["y_center"].values
    ))

    if len(raw_points) < MIN_TRAJECTORY_LENGTH:
        continue

    plt.plot(
        person_data["x_center"],
        person_data["y_center"],
        marker="o",
        markersize=2,
        linewidth=2,
        label=f"Person {person_id}"
    )

plt.gca().invert_yaxis()
plt.title("Raw People Trajectories")
plt.xlabel("X position")
plt.ylabel("Y position")
plt.legend()
plt.grid(True)
plt.savefig(RAW_PLOT_PATH)
plt.close()

print(f"Raw trajectory plot saved as: {RAW_PLOT_PATH}")

# -----------------------------
# 10. Apply Kalman filter and plot smoothed trajectories
# -----------------------------

plt.figure(figsize=(10, 6))

for person_id in sorted(df["person_id"].unique()):
    person_data = df[df["person_id"] == person_id]

    raw_points = list(zip(
        person_data["x_center"].values,
        person_data["y_center"].values
    ))

    if len(raw_points) < MIN_TRAJECTORY_LENGTH:
        continue

    smoothed_points = apply_kalman_filter(raw_points)

    xs = [p[0] for p in smoothed_points]
    ys = [p[1] for p in smoothed_points]

    plt.plot(
        xs,
        ys,
        marker="o",
        markersize=2,
        linewidth=2,
        label=f"Person {person_id}"
    )

plt.gca().invert_yaxis()
plt.title("Kalman Smoothed People Trajectories")
plt.xlabel("X position")
plt.ylabel("Y position")
plt.legend()
plt.grid(True)
plt.savefig(KALMAN_PLOT_PATH)
plt.close()

print(f"Kalman trajectory plot saved as: {KALMAN_PLOT_PATH}")