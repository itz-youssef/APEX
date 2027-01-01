# APEX | Adaptive Pose & Action Intelligence

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)

A computer vision prototype that brings body pose, hand state, facial landmark analysis and temporal motion summaries into one annotated video interface.

## Processing architecture

```mermaid
flowchart LR
 A[Video] --> B[YOLOv8n-pose]
 B --> C[Joint angles and hand geometry]
 C --> D[Action rules / optional LSTM]
 A --> E[Face analysis thread]
 D --> F[HUD]
 E --> F
 D --> G[Session memory / SQLite]
```

- Extracts 17 body keypoints, computes joint angles and estimates posture from geometry.
- Rule-based classification of standing, walking, sitting, raising arms and squatting; optional 30-frame LSTM input.
- Hand-state estimates use pose keypoints, not a dedicated finger-tracking network.
- Face processing uses OpenCV and optionally YuNet/LBF landmark files; facial expression heuristics are not reliable indicators of internal emotion.
- RAM histories, pattern summaries and SQLite persistence support session comparisons.

## Run

```bash
pip install ultralytics opencv-contrib-python torch numpy
python -c "from detector import run; run(source=0, lstm_path=None)"
```

Replace `0` with an authorized video path if needed. The original script references a video not included here. Optional face landmark model files must be supplied separately. Press Q to quit or S to save a session. The webcam implementation opens separate captures for the face thread; some devices may need a single-stream adaptation.

## Scope

[detector.py](detector.py) is the entry point. The repo contains an optional LSTM architecture but no trained action checkpoint; default operation is heuristic. Posture and expression labels are estimates, not health or emotion assessments. Use only with appropriate consent; avoid storing personal data unnecessarily. No guaranteed real-time throughput or accuracy is claimed.
