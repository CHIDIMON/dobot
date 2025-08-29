import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import glob
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ================== ตั้งค่า ==================
SAVE_DIR = "asl_dataset"
ALLOWED_LABELS = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in ("J","Z")]

# ================== โหลดข้อมูล ==================
csv_files = glob.glob(f"{SAVE_DIR}/*.csv")
dfs = [pd.read_csv(f) for f in csv_files]
data = pd.concat(dfs, ignore_index=True)

X = data[[c for c in data.columns if c.startswith("f")]].values
y = data['label'].values

# ================== Train โมเดล ==================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)
print("Model trained. Test accuracy:", clf.score(X_test, y_test))

# ================== Mediapipe ==================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# ================== ฟังก์ชันคำนวณฟีเจอร์ ==================
def extract_features(landmarks):
    feats = []
    pts = np.array(landmarks)
    scale = np.linalg.norm(pts[9]-pts[0])+1e-6
    ptsn = (pts-pts[0])/scale
    wrist = ptsn[0]

    # ระยะข้อมือ -> ปลายนิ้ว
    for tip_id in [4,8,12,16,20]:
        feats.append(float(np.linalg.norm(ptsn[tip_id]-wrist)))

    # มุมข้อ
    def angle(v1,v2):
        cosang = np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)+1e-9)
        return float(np.degrees(np.arccos(np.clip(cosang,-1,1))))

    finger_joints = {"index":[5,6,7,8],"middle":[9,10,11,12],"ring":[13,14,15,16],"pinky":[17,18,19,20]}
    for (mcp,pip,dip,tip) in finger_joints.values():
        v1 = ptsn[pip]-ptsn[mcp]
        v2 = ptsn[dip]-ptsn[pip]
        v3 = ptsn[tip]-ptsn[dip]
        feats.append(angle(v1,v2))
        feats.append(angle(v2,v3))

    # ความต่างพิกัดปลายนิ้ว
    for tip_id in [4,8,12,16,20]:
        diff = ptsn[tip_id]-wrist
        feats.extend(diff.tolist())

    # dot product คู่เวกเตอร์ MCP->TIP
    tip_mcp_pairs = [(4,1),(8,5),(12,9),(16,13),(20,17)]
    vecs = [ptsn[tip]-ptsn[mcp] for tip,mcp in tip_mcp_pairs]
    for i in range(len(vecs)):
        for j in range(i+1,len(vecs)):
            feats.append(float(np.dot(vecs[i],vecs[j])))

    return np.array(feats,dtype=np.float32)

# ================== Real-time Detection ==================
cap = cv2.VideoCapture(0)
hands = mp_hands.Hands(max_num_hands=1, model_complexity=1)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
            landmarks = [(lm.x,lm.y,lm.z) for lm in hand_lms.landmark]
            feats = extract_features(landmarks)
            pred_label = clf.predict([feats])[0]
            cv2.putText(frame,f"Predicted: {pred_label}",(10,50),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    cv2.imshow("ASL Real-time", frame)
    key = cv2.waitKey(1)
    if key==27:  # ESC เพื่อออก
        break

cap.release()
cv2.destroyAllWindows()