# People Trajectory Tracking

Multi-object tracking and trajectory analysis project developed in Python using YOLOv11, ByteTrack and Kalman Filtering.

The system detects and tracks people in a video, extracts their trajectories, computes movement statistics, and visualizes their paths over time.

---

## Features

* Person Detection using YOLOv11
* Multi-Object Tracking using ByteTrack
* Trajectory Extraction
* Kalman Filter Trajectory Smoothing
* Movement Statistics Analysis
* CSV Export
* Trajectory Visualization
* Annotated Video Generation

---

## Technologies

* Python
* OpenCV
* Ultralytics YOLOv11
* ByteTrack
* NumPy
* Pandas
* Matplotlib

---

## Pipeline

1. Detect people using YOLOv11.
2. Assign unique tracking IDs using ByteTrack.
3. Extract center coordinates for each tracked person.
4. Save trajectory data to CSV.
5. Apply Kalman filtering for trajectory smoothing.
6. Compute movement statistics.
7. Generate trajectory visualizations and annotated video.

---

## Results

### Raw Trajectories

![Raw Trajectories](trajectory_plot.png)

### Kalman Smoothed Trajectories

![Kalman Trajectories](kalman_trajectory_plot.png)

---

## Example Statistics

| Person   | Duration (s) | Distance (px) | Average Speed (px/s) |
| -------- | ------------ | ------------- | -------------------- |
| Person 1 | 10.38        | 374.43        | 36.09                |
| Person 2 | 18.04        | 607.25        | 33.66                |
| Person 3 | 15.58        | 1181.12       | 75.79                |
| Person 4 | 8.96         | 507.13        | 56.61                |

---

## Generated Files

* output_video.mp4
* trajectories.csv
* person_summary.csv
* trajectory_plot.png
* kalman_trajectory_plot.png

---

## Future Improvements

* DeepSORT integration
* Re-identification models
* Real-world speed estimation
* Crowd analytics
* Heatmap generation

---

## Author

Matea Koković

Faculty of Electrical Engineering (ETF), University of Belgrade
