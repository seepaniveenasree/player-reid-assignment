# Player Re-Identification in Football Matches

This project implements a basic **Player Re-ID system** using YOLO for detection and HSV color histograms for re-identification across frames.

---

## 1. Setup Instructions

### Clone & Enter Project
```bash
git clone https://github.com/yourusername/player-reid-assignment.git
cd player-reid-assignment
Create Virtual Environment (Recommended)
python -m venv venv
source venv/bin/activate   # Linux / Mac
venv\Scripts\activate      # Windows
Install Dependencies
pip install -r requirements.txt

### 2. Running the Code
python src/main.py

Input / Output

Input video: data/input.mp4

Output video: outputs/output.mp4

Output detections: outputs/output.jsonl

During runtime, a window will show the detections. Press q to exit.

### 3. Methodology

Detection: YOLO finds players in each frame.

Feature Extraction: HSV histogram per bounding box.

Matching: Bhattacharyya distance compares histograms.

Re-ID: IDs are reused if similarity is high, otherwise new IDs assigned.

### 4. Limitations

Similar jersey colors may cause ID confusion.

Occlusion and fast motion can break tracking.

Uses only color features (no deep embeddings).

### 5. Outputs

outputs/output.mp4 → Video with IDs

outputs/output.jsonl → Frame-wise detections

### 6. Future Work

Use deep Re-ID embeddings instead of histograms.

Add temporal smoothing / motion cues.

Extend to multi-camera scenarios.

