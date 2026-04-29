"""
Step 3: 영상 → MediaPipe로 관절 데이터 추출
- 손(21 landmarks) + 몸(33 landmarks) + 얼굴(468 landmarks)
- 결과: sign_id별 JSON (frame-by-frame 관절 좌표)

설치: pip install mediapipe opencv-python
"""
import cv2
import json
import mediapipe as mp
from pathlib import Path

VIDEO_DIR = Path("collected_data/videos")
POSE_DIR = Path("collected_data/pose_data")
POSE_DIR.mkdir(parents=True, exist_ok=True)

mp_holistic = mp.solutions.holistic


def extract_landmarks(results) -> dict:
    def lm_to_list(landmarks):
        if not landmarks:
            return None
        return [[lm.x, lm.y, lm.z] for lm in landmarks.landmark]

    return {
        "pose": lm_to_list(results.pose_landmarks),
        "left_hand": lm_to_list(results.left_hand_landmarks),
        "right_hand": lm_to_list(results.right_hand_landmarks),
    }


def process_video(video_path: Path) -> list[dict]:
    cap = cv2.VideoCapture(str(video_path))
    frames = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=2,
        min_detection_confidence=0.5,
    ) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)
            frames.append(extract_landmarks(results))

    cap.release()
    return frames


video_files = list(VIDEO_DIR.glob("*.mp4"))
print(f"영상 {len(video_files)}개 처리 시작...")

for i, video_path in enumerate(video_files):
    sign_id = video_path.stem
    output_path = POSE_DIR / f"{sign_id}.json"

    if output_path.exists():
        print(f"[{i+1}/{len(video_files)}] {sign_id} → 건너뜀 (이미 처리됨)")
        continue

    print(f"[{i+1}/{len(video_files)}] {sign_id} 처리 중...")
    frames = process_video(video_path)

    with open(output_path, "w") as f:
        json.dump({
            "sign_id": sign_id,
            "frame_count": len(frames),
            "fps": 30,
            "frames": frames,
        }, f)

    print(f"  → {len(frames)} 프레임 저장")

print("\n포즈 추출 완료!")
