import cv2
import mediapipe as mp
import numpy as np
import csv
import os
from collections import defaultdict
from datetime import datetime

# ================== ตั้งค่า ==================
SAVE_DIR = "asl_dataset"       # โฟลเดอร์เก็บข้อมูล
BURST_SAMPLES = 15             # จำนวนเฟรมที่จะเก็บเมื่อกด R
ALLOWED_LABELS = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in ("J","Z")]

# ================== Mediapipe ==================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# ============ ฟังก์ชันสร้างฟีเจอร์ ============
def extract_features(landmarks):
    pts = np.array(landmarks)
    scale = np.linalg.norm(pts[9] - pts[0]) + 1e-6
    ptsn = (pts - pts[0]) / scale
    wrist = ptsn[0]

    feats = []
    # ระยะ wrist -> fingertip
    for tip_id in [4, 8, 12, 16, 20]:
        feats.append(float(np.linalg.norm(ptsn[tip_id] - wrist)))

    # มุมของนิ้ว
    finger_joints = {
        "index":  [5, 6, 7, 8],
        "middle": [9, 10, 11, 12],
        "ring":   [13, 14, 15, 16],
        "pinky":  [17, 18, 19, 20],
    }

    def angle(v1, v2):
        v1 = v1.astype(np.float64); v2 = v2.astype(np.float64)
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2)+1e-9)
        return float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))

    for (mcp, pip, dip, tip) in finger_joints.values():
        v1 = ptsn[pip] - ptsn[mcp]
        v2 = ptsn[dip] - ptsn[pip]
        v3 = ptsn[tip] - ptsn[dip]
        feats.append(angle(v1, v2))
        feats.append(angle(v2, v3))

    # dx, dy, dz ของปลายนิ้วเทียบ wrist
    for tip_id in [4, 8, 12, 16, 20]:
        diff = ptsn[tip_id] - wrist
        feats.extend(diff.tolist())

    # dot product คู่ MCP->TIP ของนิ้วต่าง ๆ
    tip_mcp_pairs = [(4,1), (8,5), (12,9), (16,13), (20,17)]
    vecs = [ptsn[tip]-ptsn[mcp] for tip,mcp in tip_mcp_pairs]
    for i in range(len(vecs)):
        for j in range(i+1, len(vecs)):
            feats.append(float(np.dot(vecs[i], vecs[j])))

    return np.array(feats, dtype=np.float32)

# ============ เครื่องมือบันทึก CSV ============
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def csv_path_for_label(label):
    return os.path.join(SAVE_DIR, f"{label}.csv")

def append_row(csv_path, row, header=None):
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if (not file_exists) and (header is not None):
            writer.writerow(header)
        writer.writerow(row)

# ============ main loop ============
def main():
    ensure_dir(SAVE_DIR)
    cap = cv2.VideoCapture(0)  # macOS / M1 ไม่ต้อง CAP_DSHOW
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Please check permission and device index.")

    hands = mp_hands.Hands(max_num_hands=1, model_complexity=1)
    current_label = "A"
    per_label_counts = defaultdict(int)
    last_saved_info = ""
    header_cache = None
    burst_left = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[DBG] empty frame. Check camera permission.")
            continue
        else:
            print("[DBG] got frame", frame.shape)

        frame = cv2.flip(frame, 1)  # กระจก
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        feats = None
        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
                landmarks = [(lm.x, lm.y, lm.z) for lm in hand_lms.landmark]
                feats = extract_features(landmarks)

        # แสดงสถานะ
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 90), (0,0,0), -1)
        cv2.putText(frame, f"Label: {current_label} (J,Z not allowed)", (10,25),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        cv2.putText(frame, "Keys: [A-Z]=set label  S=save  R=burst  3/ESC=quit", (10,50),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(200,255,200),1)
        cv2.putText(frame, f"Saved: {dict(per_label_counts)}", (10,75),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(200,200,255),1)
        if last_saved_info:
            cv2.putText(frame, last_saved_info, (10,h-12),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

        cv2.imshow("ASL Data Collector", frame)
        key = cv2.waitKey(1) & 0xFF

        # Burst mode
        if burst_left > 0 and feats is not None:
            if header_cache is None:
                header_cache = [f"f{i}" for i in range(len(feats))] + ["label","t"]
            row = feats.tolist() + [current_label, datetime.now().isoformat()]
            append_row(csv_path_for_label(current_label), row, header=header_cache)
            per_label_counts[current_label] += 1
            burst_left -= 1
            last_saved_info = f"BURST saving {current_label} ... left {burst_left}"

        # Quit
        if key in [27, ord('q'), ord('3')]:
            break

        # Set label
        if ord('A') <= key <= ord('Z'):
            candidate = chr(key)
            if candidate in ALLOWED_LABELS:
                current_label = candidate
                last_saved_info = f"Current label set to {current_label}"
            else:
                last_saved_info = "J and Z are disabled."

        # Save single sample
        if key in [ord('s'), ord('S')] and feats is not None:
            if header_cache is None:
                header_cache = [f"f{i}" for i in range(len(feats))] + ["label","t"]
            row = feats.tolist() + [current_label, datetime.now().isoformat()]
            append_row(csv_path_for_label(current_label), row, header=header_cache)
            per_label_counts[current_label] += 1
            last_saved_info = f"Saved 1 sample for {current_label}"
        elif key in [ord('s'), ord('S')]:
            last_saved_info = "Hand not detected. Nothing saved."

        # Start burst
        if key in [ord('1'), ord('2')]:
            burst_left = BURST_SAMPLES
            last_saved_info = f"Start BURST x{BURST_SAMPLES} for {current_label}"

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
