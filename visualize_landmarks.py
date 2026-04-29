"""
MediaPipe 관절 시각화 도구
────────────────────────────────────────────
사용법:
  python visualize_landmarks.py                    ← test_video.mp4 사용
  python visualize_landmarks.py <영상파일.mp4>     ← 원하는 파일 지정
  python visualize_landmarks.py --cam              ← 웹캠 실시간 모드

키 조작:
  q / ESC  : 종료
  Space    : 일시정지 / 재생
  s        : 현재 프레임 스크린샷 저장 (screenshot_NNNN.png)
  +/-      : 재생 속도 조절 (0.5× ~ 3.0×)
  h        : 손 랜드마크 ON/OFF
  p        : 포즈 랜드마크 ON/OFF

표시 색상:
  🟢 초록  : 왼손  (21개)
  🔴 빨강  : 오른손 (21개)
  🔵 파랑  : 몸통 포즈 (33개)
────────────────────────────────────────────
"""

import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# ── 모델 경로 ──────────────────────────────────────────────
MODEL_DIR  = Path("models")
POSE_MODEL = MODEL_DIR / "pose_landmarker.task"
HAND_MODEL = MODEL_DIR / "hand_landmarker.task"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_URLS = {
    POSE_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/latest/"
        "pose_landmarker_lite.task"
    ),
    HAND_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/"
        "hand_landmarker.task"
    ),
}

# ── 색상 팔레트 ────────────────────────────────────────────
CLR_LEFT   = (0,   220,  60)   # 초록 (왼손)
CLR_RIGHT  = (0,   80,  255)   # 빨강 (오른손)
CLR_POSE   = (255, 160,   0)   # 주황 (몸통)
CLR_BG     = (15,  15,   15)   # 패널 배경
CLR_TEXT   = (230, 230, 230)   # HUD 텍스트

# ── 커넥션 직접 정의 (Tasks API 호환) ───────────────────────
# 손 21개 관절 연결
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),          # 엄지
    (0,5),(5,6),(6,7),(7,8),          # 검지
    (0,9),(9,10),(10,11),(11,12),     # 중지
    (0,13),(13,14),(14,15),(15,16),   # 약지
    (0,17),(17,18),(18,19),(19,20),   # 소지
    (5,9),(9,13),(13,17),             # 손바닥 횡단
]
# 포즈 33개 관절 연결 (COCO 기반)
POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),          # 얼굴 왼쪽
    (0,4),(4,5),(5,6),(6,8),          # 얼굴 오른쪽
    (9,10),                           # 입
    (11,12),                          # 어깨
    (11,13),(13,15),(15,17),(15,19),(15,21),(17,19),  # 왼팔
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),  # 오른팔
    (11,23),(12,24),(23,24),          # 몸통
    (23,25),(25,27),(27,29),(27,31),(29,31),  # 왼다리
    (24,26),(26,28),(28,30),(28,32),(30,32),  # 오른다리
]


# ── 모델 다운로드 ─────────────────────────────────────────
def ensure_models():
    for path, url in MODEL_URLS.items():
        if path.exists():
            continue
        print(f"모델 다운로드 중: {path.name} ...")
        urllib.request.urlretrieve(url, path)
        print(f"  ✓ 완료 ({path.stat().st_size // 1024:,} KB)")


# ── 관절 좌표 → 픽셀 ──────────────────────────────────────
def lm_to_px(lm, w, h):
    return int(lm.x * w), int(lm.y * h)


def lm_list_to_px(lm_list, w, h):
    return [(int(lm.x * w), int(lm.y * h)) for lm in lm_list]


# ── 뼈대 그리기 ───────────────────────────────────────────
def draw_skeleton(frame, pts, connections, color, node_r=4, line_w=2):
    for a, b in connections:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], color, line_w, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(frame, pt, node_r + 1, (0, 0, 0), -1)
        cv2.circle(frame, pt, node_r, color, -1, cv2.LINE_AA)


# ── 손 그리기 ─────────────────────────────────────────────
def draw_hands(frame, hand_res, w, h, show_hands):
    if not show_hands:
        return 0, 0
    lh_count = rh_count = 0
    for i, handedness in enumerate(hand_res.handedness):
        label = handedness[0].display_name       # 'Left' / 'Right'
        lms   = hand_res.hand_landmarks[i]
        pts   = lm_list_to_px(lms, w, h)
        color = CLR_LEFT if label == "Left" else CLR_RIGHT
        draw_skeleton(frame, pts, HAND_CONNECTIONS, color)
        # 손목 라벨
        wx, wy = pts[0]
        tag = "왼손" if label == "Left" else "오른손"
        cv2.putText(frame, tag, (wx + 8, wy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        if label == "Left":
            lh_count = 1
        else:
            rh_count = 1
    return lh_count, rh_count


# ── 포즈 그리기 ───────────────────────────────────────────
def draw_pose(frame, pose_res, w, h, show_pose):
    if not show_pose or not pose_res.pose_landmarks:
        return False
    lms = pose_res.pose_landmarks[0]
    pts = lm_list_to_px(lms, w, h)
    draw_skeleton(frame, pts, POSE_CONNECTIONS, CLR_POSE, node_r=3, line_w=2)
    return True


# ── HUD (정보 패널) ───────────────────────────────────────
def draw_hud(frame, info: dict):
    h, w = frame.shape[:2]
    panel_w = 260
    overlay  = frame.copy()

    # 반투명 패널
    cv2.rectangle(overlay, (0, 0), (panel_w, 195), CLR_BG, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    lines = [
        (f"[영상]  {info['name'][:22]}",          CLR_TEXT),
        (f"프레임  {info['frame']:>5} / {info['total']:>5}", CLR_TEXT),
        (f"FPS     {info['fps']:.1f}  ×{info['speed']:.1f}", CLR_TEXT),
        (f"포즈    {'ON' if info['show_pose'] else 'OFF'}   "
         f"손  {'ON' if info['show_hands'] else 'OFF'}",     CLR_TEXT),
        (f"왼손 {'✓' if info['lh'] else '✗'}   오른손 {'✓' if info['rh'] else '✗'}", CLR_TEXT),
        ("",                                         CLR_TEXT),
        ("[Space] 일시정지  [s] 저장",               (160, 160, 160)),
        ("[h] 손  [p] 포즈  [+/-] 속도",             (160, 160, 160)),
        ("[q/ESC] 종료",                              (160, 160, 160)),
    ]
    for j, (txt, col) in enumerate(lines):
        cv2.putText(frame, txt, (8, 22 + j * 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)


# ── 메인 시각화 루프 ──────────────────────────────────────
def run(source, use_cam=False):
    ensure_models()

    # 검출기 옵션
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
    )
    hand_opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )

    cap = cv2.VideoCapture(0 if use_cam else str(source))
    if not cap.isOpened():
        sys.exit(f"[ERROR] 영상을 열 수 없습니다: {source}")

    src_fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total     = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not use_cam else 0
    w         = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h         = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    name      = "웹캠" if use_cam else Path(source).name

    win_name  = "MediaPipe 관절 시각화  (q=종료)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, min(w, 1280), min(h, 720))

    paused     = False
    show_hands = True
    show_pose  = True
    speed      = 1.0
    frame_idx  = 0
    screenshot = 0

    prev_fps_time = time.perf_counter()
    display_fps   = 0.0

    with vision.PoseLandmarker.create_from_options(pose_opts) as pose_det, \
         vision.HandLandmarker.create_from_options(hand_opts) as hand_det:

        while True:
            key = cv2.waitKey(1) & 0xFF

            # ── 키 처리 ──────────────────────────────────
            if key in (ord('q'), 27):
                break
            elif key == ord(' '):
                paused = not paused
            elif key == ord('h'):
                show_hands = not show_hands
            elif key == ord('p'):
                show_pose = not show_pose
            elif key in (ord('+'), ord('=')):
                speed = min(speed + 0.25, 3.0)
            elif key == ord('-'):
                speed = max(speed - 0.25, 0.25)
            elif key == ord('s'):
                fname = f"screenshot_{screenshot:04d}.png"
                cv2.imwrite(fname, frame if 'frame' in dir() else np.zeros((h,w,3),np.uint8))
                print(f"  📸 저장: {fname}")
                screenshot += 1

            if paused:
                cv2.imshow(win_name, frame if 'frame' in dir() else
                           np.zeros((h, w, 3), np.uint8))
                continue

            ret, frame = cap.read()
            if not ret:
                if not use_cam:
                    # 영상 끝 → 처음으로
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                    continue
                break

            ts_ms  = int(frame_idx * 1000 / src_fps)
            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )

            pose_res = pose_det.detect_for_video(mp_img, ts_ms)
            hand_res = hand_det.detect_for_video(mp_img, ts_ms)

            # 시각화
            lh, rh = draw_hands(frame, hand_res, w, h, show_hands)
            draw_pose(frame, pose_res, w, h, show_pose)

            # FPS 측정
            now = time.perf_counter()
            display_fps = 0.9 * display_fps + 0.1 * (1.0 / max(now - prev_fps_time, 1e-6))
            prev_fps_time = now

            draw_hud(frame, {
                "name": name, "frame": frame_idx, "total": total,
                "fps": display_fps, "speed": speed,
                "show_pose": show_pose, "show_hands": show_hands,
                "lh": lh, "rh": rh,
            })

            cv2.imshow(win_name, frame)
            frame_idx += 1

            # 속도 조절 딜레이
            wait_ms = int(1000 / (src_fps * speed))
            cv2.waitKey(max(1, wait_ms - 1))

    cap.release()
    cv2.destroyAllWindows()
    print("종료")


# ── 진입점 ────────────────────────────────────────────────
if __name__ == "__main__":
    args = sys.argv[1:]

    if "--cam" in args:
        run(0, use_cam=True)
    elif args:
        video_path = Path(args[0])
        if not video_path.exists():
            sys.exit(f"[ERROR] 파일 없음: {video_path}")
        run(video_path)
    else:
        # 기본: test_video.mp4
        default = Path("test_video.mp4")
        if not default.exists():
            sys.exit(
                "[ERROR] test_video.mp4 가 없습니다.\n"
                "사용법: python visualize_landmarks.py <영상파일.mp4>\n"
                "       python visualize_landmarks.py --cam"
            )
        print(f"기본 영상 사용: {default}")
        run(default)
