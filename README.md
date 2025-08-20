# Player Re-Identification in Football Matches

This project implements a basic **Player Re-ID system** using YOLO for detection and HSV color histograms for re-identification across frames.

---

## Setup

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd liat_ai_assignment
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Download the Model:**
    The YOLO model is required to run the detection. Download it from the link below:

    * [**Download model.pt from Google Drive**](https://drive.google.com/file/d/1-5fOSHOSB9UXyP_enOoZNAMScrePVcMD/view)

    After downloading, place the `model.pt` file inside the `data/` directory. Your project structure should look like this:
    ```
    liat_ai_assignment/
    ├── data/
    │   └── model.pt  <-- Place the downloaded model here
    ├── src/
    └── README.md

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

