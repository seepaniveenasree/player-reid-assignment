# src/main.py

import cv2
import json
from ultralytics import YOLO
import numpy as np

# --- Configuration ---
MODEL_PATH = 'data/model.pt'
VIDEO_PATH = 'data/15sec_input_720p.mp4'
OUTPUT_JSONL = 'output.jsonl'
OUTPUT_VIDEO = 'output.mp4'

# Simple tracker (ID assignment)
next_id = 0
player_histograms = {}  # id -> histogram


def extract_color_histogram(frame, bbox):
    """Extracts a color histogram from the bounding box area of a player."""
    x1, y1, x2, y2 = map(int, bbox)
    player_roi = frame[y1:y2, x1:x2]

    if player_roi.size == 0:
        return None

    hsv_roi = cv2.cvtColor(player_roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv_roi], [0], None, [16], [0, 180])
    cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
    return hist.flatten()


def match_player(hist):
    """Match histogram with existing players or assign new ID."""
    global next_id

    best_id = None
    best_score = 1e9  # lower is better

    for pid, ref_hist in player_histograms.items():
        score = cv2.compareHist(hist.astype("float32"), ref_hist.astype("float32"), cv2.HISTCMP_BHATTACHARYYA)
        if score < best_score:
            best_score = score
            best_id = pid

    if best_score > 0.5 or best_id is None:
        # New player
        next_id += 1
        best_id = next_id
        player_histograms[best_id] = hist
    else:
        # Update histogram for stability
        player_histograms[best_id] = hist

    return best_id


def main():
    global next_id
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    # Get video properties for output
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    frame_idx = 0
    with open(OUTPUT_JSONL, "w") as f:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            results = model(frame, classes=[0], verbose=False)

            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                hist = extract_color_histogram(frame, (x1, y1, x2, y2))

                if hist is not None:
                    pid = match_player(hist)

                    # Draw
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID {pid}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                    # Save to JSONL
                    record = {
                        "frame": frame_idx,
                        "id": pid,
                        "bbox": [int(x1), int(y1), int(x2), int(y2)]
                    }
                    f.write(json.dumps(record) + "\n")

            # Write to output video
            out.write(frame)

            # Display live
            cv2.imshow("Player Re-ID", frame)
            frame_idx += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
