# src/main.py

import cv2
import json
from ultralytics import YOLO
import numpy as np
from collections import deque

# --- Configuration ---
MODEL_PATH = 'data/model.pt'
VIDEO_PATH = 'data/15sec_input_720p.mp4'
OUTPUT_JSONL = 'outputs/output.jsonl'
OUTPUT_VIDEO = 'outputs/output.mp4'

# The correct class ID for "player" based on our diagnostic run.
PLAYER_CLASS_ID = 2 

# --- Improved Tracker State ---
next_id = 0
player_state = {}  # id -> {'hist': histogram, 'last_seen': frame_num, 'position': [x, y]}
DETECTION_TIMEOUT = 100 # Remove player ID if not seen for this many frames
MAX_DISTANCE = 200 # Max pixel distance to consider a match

def extract_color_histogram(frame, bbox):
    """Extracts a color histogram from the bounding box area of a player."""
    x1, y1, x2, y2 = map(int, bbox)
    
    y1 = max(0, y1)
    y2 = min(frame.shape[0], y2)
    x1 = max(0, x1)
    x2 = min(frame.shape[1], x2)
    
    player_roi = frame[y1:y2, x1:x2]

    if player_roi.size == 0 or player_roi.shape[0] < 10 or player_roi.shape[1] < 10:
        return None

    hsv_roi = cv2.cvtColor(player_roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv_roi], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
    return hist.flatten()


def match_player(hist, bbox, frame_idx):
    """Match histogram with existing players or assign a new ID."""
    global next_id

    # Get the center position of the current detection
    x_center = (bbox[0] + bbox[2]) / 2
    y_center = (bbox[1] + bbox[3]) / 2

    best_id = None
    best_score = 1.0  

    # IMPROVEMENT: Only consider players that are nearby or recently seen
    for pid, state in list(player_state.items()):
        # Remove old IDs that have not been seen
        if frame_idx - state['last_seen'] > DETECTION_TIMEOUT:
            del player_state[pid]
            continue
        
        # Calculate distance from last known position
        last_x, last_y = state['position']
        distance = np.sqrt((x_center - last_x)**2 + (y_center - last_y)**2)
        
        # Only compare if the detection is within a reasonable distance
        if distance < MAX_DISTANCE:
            score = cv2.compareHist(hist.astype("float32"), state['hist'].astype("float32"), cv2.HISTCMP_BHATTACHARYYA)
            if score < best_score:
                best_score = score
                best_id = pid

    if best_score > 0.4 or best_id is None:
        # It's a new player, assign a new ID
        next_id += 1
        best_id = next_id
        player_state[best_id] = {
            'hist': hist, 
            'last_seen': frame_idx,
            'position': [x_center, y_center]
        }
    else:
        # It's an existing player, update their state for stability
        alpha = 0.5
        player_state[best_id]['hist'] = (1 - alpha) * player_state[best_id]['hist'] + alpha * hist
        player_state[best_id]['last_seen'] = frame_idx
        player_state[best_id]['position'] = [x_center, y_center]

    return best_id


def main():
    """Main function to run the player re-identification pipeline."""
    try:
        model = YOLO(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"Error: Could not load the model from {MODEL_PATH}. Check file path.")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print(f"Error: Could not open video file at {VIDEO_PATH}")
        return

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    frame_idx = 0
    with open(OUTPUT_JSONL, "w") as f:
        print(f"Starting video processing: {VIDEO_PATH}")
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("End of video stream.")
                break

            results = model(frame, classes=[PLAYER_CLASS_ID], verbose=False)

            if results and results[0].boxes:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    bbox_width = x2 - x1
                    bbox_height = y2 - y1
                    if bbox_width < 20 or bbox_height < 40:
                        continue 

                    hist = extract_color_histogram(frame, (x1, y1, x2, y2))

                    if hist is not None:
                        pid = match_player(hist, [x1, y1, x2, y2], frame_idx)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f"ID {pid}", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        record = {
                            "frame": frame_idx, "id": pid, "bbox": [int(x1), int(y1), int(x2), int(y2)]
                        }
                        f.write(json.dumps(record) + "\n")

            out.write(frame)
            cv2.imshow("Player Re-ID", frame)
            
            if frame_idx % 100 == 0:
                print(f"Processed frame {frame_idx}")

            frame_idx += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Processing complete. Output video saved to {OUTPUT_VIDEO} and logs to {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()