"""
word_video_mapping.csv → MediaPipe → .npy 저장

저장 형식: keypoints/{word}.npy  shape=(frames, 75, 3)
  [  0: 21] 왼손  21개 (x, y, z)
  [ 21: 42] 오른손 21개 (x, y, z)
  [ 42: 75] 몸통  33개 (x, y, z)

실행 전:
  pip install mediapipe opencv-python numpy requests
"""
import csv
import json
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import requests
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# ── 경로 설정 ─────────────────────────────────────────────
CSV_FILE   = Path("word_video_mapping.csv")
JSON_FILE  = Path("sign_video_urls.json")
OUTPUT_DIR = Path("keypoints")
LOG_FILE   = Path("extract_log.csv")
MODEL_DIR  = Path("models")

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

POSE_MODEL = MODEL_DIR / "pose_landmarker.task"
HAND_MODEL = MODEL_DIR / "hand_landmarker.task"

MODEL_URLS = {
    POSE_MODEL: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    HAND_MODEL: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}


# ── 모델 다운로드 ─────────────────────────────────────────
def ensure_models():
    for path, url in MODEL_URLS.items():
        if path.exists():
            continue
        print(f"모델 다운로드: {path.name}...")
        urllib.request.urlretrieve(url, path)
        print(f"  완료 ({path.stat().st_size // 1024:,}KB)")


# ── CSV / JSON 로드 ───────────────────────────────────────
def load_mapping() -> list[dict]:
    if not CSV_FILE.exists():
        if not JSON_FILE.exists():
            sys.exit(
                f"[ERROR] {CSV_FILE} 또는 {JSON_FILE} 가 없습니다.\n"
                "먼저 fetch_sign_videos.py 를 실행하세요."
            )
        print(f"{CSV_FILE} 없음 → {JSON_FILE} 에서 자동 생성...")
        with open(JSON_FILE, encoding="utf-8") as f:
            data = json.load(f)
        rows = [
            {"word": w, "video_url": info["video_url"].replace("http://", "https://")}
            for w, info in data.items()
            if info.get("video_url", "").endswith(".mp4")
        ]
        with open(CSV_FILE, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["word", "video_url"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"  {len(rows)}개 항목 → {CSV_FILE} 생성\n")

    with open(CSV_FILE, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    # 컬럼명 자동 감지
    if rows:
        keys = list(rows[0].keys())
        word_col = next((k for k in keys if "word" in k.lower() or "단어" in k), keys[0])
        url_col  = next((k for k in keys if "url"  in k.lower() or "영상" in k),
                        keys[1] if len(keys) > 1 else keys[0])
        if word_col != "word" or url_col != "video_url":
            rows = [{"word": r[word_col],
                     "video_url": r[url_col].replace("http://", "https://")}
                    for r in rows]

    return rows


# ── 로그 ──────────────────────────────────────────────────
def load_done() -> set[str]:
    if not LOG_FILE.exists():
        return set()
    with open(LOG_FILE, encoding="utf-8") as f:
        return {r["word"] for r in csv.DictReader(f) if r.get("status") == "ok"}


def write_log(word: str, status: str, frames: int = 0):
    new_file = not LOG_FILE.exists()
    with open(LOG_FILE, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["word", "status", "frames"])
        if new_file:
            w.writeheader()
        w.writerow({"word": word, "status": status, "frames": frames})


# ── 유틸 ──────────────────────────────────────────────────
def sanitize(word: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", word).strip()


def download_video(url: str, dest: Path) -> bool:
    try:
        resp = requests.get(url, timeout=60, stream=True)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)
        return True
    except Exception as e:
        print(f"\n  [DOWNLOAD ERROR] {e}")
        return False


# ── 관절 추출 ─────────────────────────────────────────────
def extract_from_video(
    video_path: Path,
    pose_det: vision.PoseLandmarker,
    hand_det: vision.HandLandmarker,
) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames: list[np.ndarray] = []
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ts_ms = int(idx * 1000 / fps)
        mp_img = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        )

        pose_res = pose_det.detect_for_video(mp_img, ts_ms)
        hand_res = hand_det.detect_for_video(mp_img, ts_ms)

        # 왼손 / 오른손 분리
        lh = rh = np.zeros((21, 3))
        for i, handedness in enumerate(hand_res.handedness):
            label = handedness[0].display_name  # 'Left' or 'Right'
            lms = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_res.hand_landmarks[i]]
            )
            if label == "Left":
                lh = lms
            else:
                rh = lms

        # 몸통
        pose = np.zeros((33, 3))
        if pose_res.pose_landmarks:
            pose = np.array(
                [[lm.x, lm.y, lm.z] for lm in pose_res.pose_landmarks[0]]
            )

        frames.append(np.concatenate([lh, rh, pose], axis=0))  # (75, 3)
        idx += 1

    cap.release()
    return np.array(frames) if frames else None  # (N, 75, 3)


# ── 진행 표시 ─────────────────────────────────────────────
def progress_bar(done: int, total: int, word: str) -> str:
    pct = done / total * 100
    filled = int(pct / 5)
    bar = "█" * filled + "░" * (20 - filled)
    return f"\r[{bar}] {pct:5.1f}%  ({done}/{total})  {word[:14]:<14}"


# ── 메인 ──────────────────────────────────────────────────
def main():
    ensure_models()

    rows = load_mapping()
    total = len(rows)
    if total == 0:
        sys.exit("[ERROR] 처리할 항목이 없습니다.")

    done_words = load_done()
    pending = [r for r in rows if r["word"] not in done_words]
    already = total - len(pending)

    print(f"총 {total}개  |  완료 {already}개  |  남은 것 {len(pending)}개\n")

    pose_opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
    )
    hand_opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )

    ok = fail = 0

    with tempfile.TemporaryDirectory() as tmp_dir, \
         vision.PoseLandmarker.create_from_options(pose_opts) as pose_det, \
         vision.HandLandmarker.create_from_options(hand_opts)  as hand_det:

        for i, row in enumerate(pending, start=1):
            word      = row["word"].strip()
            video_url = row["video_url"].strip()
            safe_name = sanitize(word)
            npy_path  = OUTPUT_DIR / f"{safe_name}.npy"

            done_so_far = already + ok + fail + i - 1
            print(progress_bar(done_so_far, total, word), end="", flush=True)

            # 다운로드
            tmp_video = Path(tmp_dir) / f"{safe_name}.mp4"
            if not download_video(video_url, tmp_video):
                fail += 1
                write_log(word, "download_error")
                continue

            # 관절 추출
            keypoints = extract_from_video(tmp_video, pose_det, hand_det)
            tmp_video.unlink(missing_ok=True)

            if keypoints is None or len(keypoints) == 0:
                fail += 1
                write_log(word, "extract_error")
                continue

            np.save(npy_path, keypoints)
            ok += 1
            write_log(word, "ok", len(keypoints))

    print(progress_bar(total, total, "완료") + " " * 10)
    print(f"\n성공 {ok + already}  실패 {fail}  →  {OUTPUT_DIR}/")
    print(f"배열 shape: (프레임수, 75, 3)")
    print(f"  왼손  [  0:21]  오른손 [21:42]  몸통 [42:75]")


if __name__ == "__main__":
    main()
