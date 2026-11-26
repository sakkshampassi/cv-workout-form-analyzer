\# Real-Time Workout Rep Counter \& Form Analyzer

![Workout Analyzer Demo](demo.gif)


A real-time computer vision pipeline that tracks human skeletal landmarks, calculates joint angles using vector geometry, and counts exercise repetitions via a state-machine heuristic.



\## Key Features

\- \*\*33-Point Pose Estimation:\*\* Uses MediaPipe BlazePose for sub-30ms CPU inference.

\- \*\*Geometric Angle Tracking:\*\* Computes real-time elbow flexion angles via 2D `arctan2` vector projections.

\- \*\*State-Machine Rep Filtering:\*\* Prevents false positives from partial movements by enforcing full extension (`>160°`) and contraction (`<35°`) thresholds.



\## Setup \& Usage

```bash

pip install -r requirements.txt

python app.py

