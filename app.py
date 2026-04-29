"""
한국수어사전 Streamlit 웹앱

탭 1: 단어 검색 + 수어 영상 재생 + 수형 설명
탭 2: 웹캠 실시간 수어 인식 (LSTM + MediaPipe)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import csv
import threading
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import pandas as pd

# ── 경로 ──────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
CSV_PATH   = BASE_DIR / "문화체육관광부 국립국어원_한국수어사전_한국어대응표현_20240909.csv"
JSON_PATH  = BASE_DIR / "sign_video_urls.json"
MODEL_PTH  = BASE_DIR / "sign_lstm.pth"
META_JSON  = BASE_DIR / "sign_lstm_meta.json"

# MediaPipe .task 파일 위치
# 한글 경로에서 MediaPipe가 파일을 못 읽으므로 영문 경로를 우선 사용
_MP_MODEL_DIR = Path("C:/mediapipe_models")  # 영문 경로 우선

def _find_task(name: str) -> Path:
    candidates = [
        _MP_MODEL_DIR / name,           # C:\mediapipe_models\ (영문, 최우선)
        BASE_DIR / name,                # 프로젝트 루트
        BASE_DIR / "models" / name,     # models/ 하위
    ]
    for p in candidates:
        if p.exists():
            return p
    return BASE_DIR / name  # fallback

POSE_TASK = _find_task("pose_landmarker.task")
HAND_TASK = _find_task("hand_landmarker.task")

# ── 페이지 설정 ───────────────────────────────────────────
st.set_page_config(
    page_title="한국수어사전",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.title("🤟 한국수어사전")
st.caption("문화체육관광부 국립국어원 데이터 기반")

# ── 데이터 로드 ───────────────────────────────────────────
@st.cache_data(show_spinner="데이터 로딩 중...")
def load_data() -> pd.DataFrame:
    rows: list[dict] = []

    if CSV_PATH.exists():
        with open(CSV_PATH, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rows.append({
                    "word":        r.get("word", "").strip(),
                    "sign":        r.get("sign", "").strip(),
                    "description": r.get("description", "").strip(),
                    "video_url":   "",
                })

    # JSON에서 영상 URL 병합
    video_map: dict[str, str] = {}
    if JSON_PATH.exists():
        with open(JSON_PATH, encoding="utf-8") as f:
            jdata = json.load(f)
        for word, info in jdata.items():
            url = info.get("video_url", "").replace("http://", "https://")
            if url:
                video_map[word.strip()] = url
                for part in word.split(","):
                    video_map[part.strip()] = url

    for r in rows:
        for part in r["word"].split(","):
            part = part.strip()
            if part in video_map:
                r["video_url"] = video_map[part]
                break

    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["word", "sign", "description", "video_url"]
    )


@st.cache_resource(show_spinner="모델 로딩 중...")
def load_model():
    if not MODEL_PTH.exists() or not META_JSON.exists():
        return None, None

    import torch
    import importlib, sys

    # train_lstm.SignLSTM 임포트
    spec = importlib.util.spec_from_file_location("train_lstm", BASE_DIR / "train_lstm.py")
    mod  = importlib.util.module_from_spec(spec)
    sys.modules["train_lstm"] = mod
    spec.loader.exec_module(mod)

    with open(META_JSON, encoding="utf-8") as f:
        meta = json.load(f)

    model = mod.SignLSTM(
        input_dim   = meta["input_dim"],
        hidden_dim  = 128,
        num_layers  = 2,
        num_classes = meta["num_classes"],
        dropout     = 0.3,
    )
    ckpt = torch.load(MODEL_PTH, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, meta


df          = load_data()
lstm_model, meta = load_model()

# ── 관절 커넥션 정의 ──────────────────────────────────────
_HAND_CONN = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]
_POSE_CONN = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),(9,10),
    (11,12),(11,13),(13,15),(15,17),(15,19),(15,21),(17,19),
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
    (11,23),(12,24),(23,24),
    (23,25),(25,27),(27,29),(27,31),(29,31),
    (24,26),(26,28),(28,30),(28,32),(30,32),
]

def _draw_skeleton_on(canvas, pts, conns, color, r=5, lw=2):
    for a, b in conns:
        if a < len(pts) and b < len(pts):
            cv2.line(canvas, pts[a], pts[b], color, lw, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(canvas, pt, r+1, (0,0,0), -1)
        cv2.circle(canvas, pt, r, color, -1, cv2.LINE_AA)

def _landmarks_to_canvas(hand_res, pose_res, W=480, H=360):
    """관절 좌표를 캔버스에 그려 BGR ndarray 반환"""
    canvas = np.full((H, W, 3), 30, dtype=np.uint8)   # 어두운 배경

    # 손
    for i, handedness in enumerate(hand_res.handedness):
        label = handedness[0].display_name
        lms   = hand_res.hand_landmarks[i]
        pts   = [(int(lm.x*W), int(lm.y*H)) for lm in lms]
        color = (60, 220, 60) if label == "Left" else (60, 80, 255)
        _draw_skeleton_on(canvas, pts, _HAND_CONN, color)
        # 라벨
        wx, wy = pts[0]
        tag = "왼손" if label == "Left" else "오른손"
        cv2.putText(canvas, tag, (wx+6, wy-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # 포즈
    if pose_res.pose_landmarks:
        lms = pose_res.pose_landmarks[0]
        pts = [(int(lm.x*W), int(lm.y*H)) for lm in lms]
        _draw_skeleton_on(canvas, pts, _POSE_CONN, (0,160,255), r=3)

    # 감지 안됐을 때 안내
    if not hand_res.hand_landmarks and not pose_res.pose_landmarks:
        cv2.putText(canvas, "관절 감지 없음", (W//2-80, H//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180,180,180), 1, cv2.LINE_AA)
    return canvas

def _build_joint_gif(video_url: str, word: str) -> bytes | None:
    """
    영상 전체 프레임 → MediaPipe → 애니메이션 GIF bytes.
    .joint_cache/<word>_joints.gif 에 캐싱.
    """
    import io, re, tempfile
    import requests as rq
    import mediapipe as mp_lib
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from PIL import Image

    safe = re.sub(r'[\\/:*?"<>|]', "_", word).strip()
    cache_dir = BASE_DIR / ".joint_cache"
    cache_dir.mkdir(exist_ok=True)
    cached = cache_dir / f"{safe}_joints.gif"

    if cached.exists():
        return cached.read_bytes()

    # ── 영상 다운로드 ─────────────────────────────────────
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        resp = rq.get(video_url, timeout=30, stream=True)
        resp.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)

        cap = cv2.VideoCapture(str(tmp_path))
        fps     = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # GIF 최대 폭 480px
        scale   = min(1.0, 480 / max(W, 1))
        out_W   = int(W * scale)
        out_H   = int(H * scale)

        # GIF는 15fps 이하로 제한
        skip    = max(1, round(fps / 15))

        pose_opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(POSE_TASK)),
            running_mode=vision.RunningMode.IMAGE,
        )
        hand_opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_TASK)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
        )

        pil_frames: list[Image.Image] = []
        with (
            vision.PoseLandmarker.create_from_options(pose_opts) as pose_det,
            vision.HandLandmarker.create_from_options(hand_opts)  as hand_det,
        ):
            fi = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if fi % skip == 0:
                    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_img = mp_lib.Image(image_format=mp_lib.ImageFormat.SRGB, data=rgb)
                    pr     = pose_det.detect(mp_img)
                    hr     = hand_det.detect(mp_img)
                    canvas = _landmarks_to_canvas(hr, pr, W=W, H=H)
                    if scale < 1.0:
                        canvas = cv2.resize(canvas, (out_W, out_H))
                    pil_frames.append(Image.fromarray(canvas))
                fi += 1
        cap.release()
    finally:
        tmp_path.unlink(missing_ok=True)

    if not pil_frames:
        return None

    # ── GIF 저장 ──────────────────────────────────────────
    dur_ms = int(skip * 1000 / fps)
    buf = io.BytesIO()
    pil_frames[0].save(
        buf, format="GIF",
        save_all=True, append_images=pil_frames[1:],
        loop=0, duration=dur_ms, optimize=True,
    )
    data = buf.getvalue()
    cached.write_bytes(data)
    return data


def _show_synced_html(video_url: str, gif_b64: str, word: str):
    """원본 영상과 관절 GIF를 나란히 표시하는 커스텀 HTML"""
    import streamlit.components.v1 as components
    html = f"""
<style>
  .sv-wrap {{
    display: flex; gap: 10px; align-items: flex-start;
    font-family: sans-serif;
  }}
  .sv-box {{ flex: 1; text-align: center; }}
  .sv-box video {{
    width: 100%; border-radius: 10px;
    background: #111;
  }}
  .sv-box img {{
    width: 100%; border-radius: 10px;
    background: #111;
  }}
  .sv-label {{
    font-size: 12px; color: #888; margin-top: 4px;
  }}
  .sv-badge {{
    display: inline-block;
    padding: 2px 8px; border-radius: 99px;
    font-size: 11px; margin-top: 4px;
  }}
  .lh {{ background:#1a4d1a; color:#6dde6d; }}
  .rh {{ background:#1a1a4d; color:#5080ff; }}
  .ps {{ background:#4d2e00; color:#ffa040; }}
</style>

<div class="sv-wrap">
  <!-- 원본 영상 -->
  <div class="sv-box">
    <video id="vOrig" src="{video_url}"
           controls muted playsinline
           style="max-height:320px"></video>
    <div class="sv-label">📹 원본 수어 영상</div>
  </div>

  <!-- 관절 GIF -->
  <div class="sv-box">
    <img id="gifJoint"
         src="data:image/gif;base64,{gif_b64}"
         alt="관절 애니메이션" style="max-height:320px" />
    <div class="sv-label">
      🦴 관절 애니메이션
      <span class="sv-badge lh">왼손</span>
      <span class="sv-badge rh">오른손</span>
      <span class="sv-badge ps">몸통</span>
    </div>
  </div>
</div>

<script>
(function() {{
  const vid = document.getElementById('vOrig');
  const gif = document.getElementById('gifJoint');
  if (!vid || !gif) return;
  const gifSrc = gif.src;

  // 영상 재생 시 GIF 리스타트
  vid.addEventListener('play', () => {{
    gif.src = '';
    setTimeout(() => {{ gif.src = gifSrc; }}, 10);
  }});
  // 영상 정지 시 GIF 정지 (마지막 프레임 유지)
  vid.addEventListener('pause', () => {{
    // GIF를 canvas에 복사해 freeze
    const c = document.createElement('canvas');
    c.width = gif.naturalWidth; c.height = gif.naturalHeight;
    c.getContext('2d').drawImage(gif, 0, 0);
    gif.src = c.toDataURL('image/png');
  }});
  // 영상 끝나면 GIF 루프 계속
  vid.addEventListener('ended', () => {{
    gif.src = gifSrc;
  }});
}})();
</script>
"""
    components.html(html, height=370)


def _draw_joint_panel(row: pd.Series, word: str):
    """
    관절 시각화 패널.
    우선순위: ① 로컬 .npy → ② 영상 전체 프레임 → 애니메이션 GIF
    """
    import re
    safe     = re.sub(r'[\\/:*?"<>|]', "_", word).strip()
    npy_path = BASE_DIR / "keypoints" / f"{safe}.npy"

    # ─── ① 로컬 npy — 슬라이더 ───────────────────────────
    if npy_path.exists():
        arr     = np.load(npy_path)
        total_f = len(arr)
        frame_i = st.slider("프레임", 0, total_f - 1, 0,
                             key=f"jslider_{word}")
        kp = arr[frame_i]
        W, H = 480, 360
        canvas = np.full((H, W, 3), 30, dtype=np.uint8)
        for slc, label, color in [
            (slice(0, 21),  "왼손",   (60, 220,  60)),
            (slice(21, 42), "오른손", (60,  80, 255)),
        ]:
            pts = [(int(kp[j, 0] * W), int(kp[j, 1] * H))
                   for j in range(*slc.indices(75))]
            _draw_skeleton_on(canvas, pts, _HAND_CONN, color)
        pts_p = [(int(kp[j, 0] * W), int(kp[j, 1] * H)) for j in range(42, 75)]
        _draw_skeleton_on(canvas, pts_p, _POSE_CONN, (0, 160, 255), r=3)
        st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB),
                 caption=f"관절 데이터 · 프레임 {frame_i}/{total_f - 1}",
                 use_container_width=True)
        st.caption("✅ 로컬 keypoints 사용")
        return

    # ─── ② 영상 URL → 전체 프레임 GIF ───────────────────
    video_url = row.get("video_url", "")
    if not video_url:
        st.info("관절 데이터 없음.\n\n`extract_landmarks.py`를 실행하면 저장된 관절을 표시합니다.")
        return

    with st.spinner("🔄 전체 프레임 관절 추출 중... (첫 실행은 10~30초 소요)"):
        try:
            gif_bytes = _build_joint_gif(video_url, word)
            if gif_bytes is None:
                st.warning("GIF 생성 실패 — 프레임을 읽을 수 없습니다.")
                return
        except Exception as e:
            st.error(f"관절 추출 실패: {e}")
            return

    import base64
    gif_b64 = base64.b64encode(gif_bytes).decode()
    _show_synced_html(video_url, gif_b64, word)


# ── 탭 ────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔍 단어 검색", "📹 실시간 수어 인식"])


# ════════════════════════════════════════════════════════
# TAB 1: 단어 검색
# ════════════════════════════════════════════════════════
with tab1:
    st.markdown(f"총 **{len(df):,}개** 단어 수록")

    query = st.text_input(
        "단어 검색",
        placeholder="예: 감사합니다, 안녕, 사랑...",
        key="search_input",
    )

    if query:
        mask    = df["word"].str.contains(query, na=False, regex=False)
        results = df[mask].reset_index(drop=True)

        if results.empty:
            st.info(f'"{query}"에 해당하는 단어가 없습니다.')
        else:
            st.write(f"**{len(results)}개** 결과")

            selected_word = st.selectbox(
                "단어 선택",
                options=results["word"].tolist(),
                index=0,
                key="word_select",
            )

            row = df[df["word"] == selected_word].iloc[0]

            col_video, col_joint, col_desc = st.columns([3, 3, 2])

            with col_video:
                st.subheader(f"수어: {selected_word}")
                if row["video_url"]:
                    st.video(row["video_url"])
                else:
                    st.warning(
                        "영상 URL이 없습니다.\n\n"
                        "`fetch_sign_videos.py` → `extract_landmarks.py` 순서로 실행하면 "
                        "3,753개 영상이 연결됩니다."
                    )
                    st.image(
                        "https://via.placeholder.com/400x300?text=No+Video",
                        use_container_width=True,
                    )

            # ── 관절 시각화 패널 ───────────────────────────
            with col_joint:
                st.subheader("🦴 관절 시각화")
                _draw_joint_panel(row, selected_word)

            with col_desc:
                st.subheader("수형 설명")
                if row["description"]:
                    st.markdown(
                        f'<div style="background:#f0f4ff;padding:16px;border-radius:8px;'
                        f'font-size:1.05rem;line-height:1.7">{row["description"]}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.write("설명 없음")
                st.caption(f"수어 표제어 번호: {row['sign']}")

    else:
        # 영상 있는 단어 먼저 보여주기 (selectbox로 바로 선택 가능)
        has_video = df[df["video_url"] != ""]

        if not has_video.empty:
            st.subheader("▶ 단어를 선택해 수어 영상·관절을 확인하세요")
            preview_word = st.selectbox(
                "단어 선택 (영상 있는 단어)",
                options=has_video["word"].tolist(),
                index=0,
                key="preview_select",
            )
            row = has_video[has_video["word"] == preview_word].iloc[0]

            col_video, col_joint, col_desc = st.columns([3, 3, 2])

            with col_video:
                st.subheader(f"수어: {preview_word}")
                st.video(row["video_url"])

            with col_joint:
                st.subheader("🦴 관절 시각화")
                _draw_joint_panel(row, preview_word)

            with col_desc:
                st.subheader("수형 설명")
                if row["description"]:
                    st.markdown(
                        f'<div style="background:#f0f4ff;padding:16px;border-radius:8px;'
                        f'font-size:1.05rem;line-height:1.7">{row["description"]}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.write("설명 없음")
                st.caption(f"수어 표제어 번호: {row['sign']}")

            st.divider()

        st.subheader("전체 단어 목록 (처음 20개)")
        st.dataframe(
            df[["word", "description"]].head(20),

            use_container_width=True,
            hide_index=True,
        )


# ════════════════════════════════════════════════════════
# TAB 2: 실시간 수어 인식
# ════════════════════════════════════════════════════════
with tab2:
    if lstm_model is None:
        st.error("❌ 모델 파일이 없습니다. `train_lstm.py`를 먼저 실행해 주세요.")
    else:
        st.success(
            f"✅ 모델 로드 완료 — **{meta['num_classes']}개** 단어 인식 가능: "
            + ", ".join(f"`{c}`" for c in meta["classes"])
        )

    if not POSE_TASK.exists() or not HAND_TASK.exists():
        st.error(
            "❌ MediaPipe 모델 파일이 없습니다.\n\n"
            "`extract_landmarks.py`를 실행하면 자동으로 다운로드됩니다."
        )
        st.stop()

    try:
        from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
        import av

        # ── 영상 프로세서 ──────────────────────────────────
        class SignRecognizer(VideoProcessorBase):
            SEQ_LEN   = 60
            INPUT_DIM = 225  # 75 × 3

            def __init__(self):
                import mediapipe as mp
                from mediapipe.tasks.python import vision
                from mediapipe.tasks.python.core.base_options import BaseOptions

                self.lock          = threading.Lock()
                self.prediction    = ""
                self.confidence    = 0.0
                self.frame_buffer: list[np.ndarray] = []
                self._model        = lstm_model
                self._classes      = meta["classes"]
                self._mp           = mp

                pose_opts = vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(POSE_TASK)),
                    running_mode=vision.RunningMode.IMAGE,
                )
                hand_opts = vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(HAND_TASK)),
                    running_mode=vision.RunningMode.IMAGE,
                    num_hands=2,
                )
                self._pose_det = vision.PoseLandmarker.create_from_options(pose_opts)
                self._hand_det = vision.HandLandmarker.create_from_options(hand_opts)

            # ── 관절 추출 ───────────────────────────────────
            def _extract(self, rgb: np.ndarray) -> np.ndarray:
                from mediapipe.tasks.python import vision
                mp_img    = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                pose_res  = self._pose_det.detect(mp_img)
                hand_res  = self._hand_det.detect(mp_img)

                lh = rh = np.zeros((21, 3), dtype=np.float32)
                for i, handedness in enumerate(hand_res.handedness):
                    lms = np.array(
                        [[lm.x, lm.y, lm.z] for lm in hand_res.hand_landmarks[i]],
                        dtype=np.float32,
                    )
                    if handedness[0].display_name == "Left":
                        lh = lms
                    else:
                        rh = lms

                pose = np.zeros((33, 3), dtype=np.float32)
                if pose_res.pose_landmarks:
                    pose = np.array(
                        [[lm.x, lm.y, lm.z] for lm in pose_res.pose_landmarks[0]],
                        dtype=np.float32,
                    )

                return np.concatenate([lh, rh, pose]).reshape(-1)  # (225,)

            # ── LSTM 추론 ────────────────────────────────────
            def _infer(self) -> tuple[str, float]:
                import torch
                import torch.nn.functional as F

                seq = np.array(self.frame_buffer[-self.SEQ_LEN:], dtype=np.float32)
                x   = torch.tensor(seq).unsqueeze(0)  # (1, 60, 225)
                with torch.no_grad():
                    probs = F.softmax(self._model(x), dim=1)
                    conf, idx = probs.max(dim=1)
                return self._classes[idx.item()], float(conf)

            # ── 프레임 처리 ─────────────────────────────────
            def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
                img_bgr = frame.to_ndarray(format="bgr24")
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                joints = self._extract(img_rgb)

                with self.lock:
                    self.frame_buffer.append(joints)

                    if len(self.frame_buffer) >= self.SEQ_LEN:
                        word, conf       = self._infer()
                        self.prediction  = word
                        self.confidence  = conf
                        self.frame_buffer = self.frame_buffer[-30:]  # 30프레임 overlap

                # 진행 바 (프레임 수집 상태)
                with self.lock:
                    buf_len = len(self.frame_buffer)
                    pred    = self.prediction
                    conf    = self.confidence

                progress = min(buf_len / self.SEQ_LEN, 1.0)
                bar_w    = int(200 * progress)
                cv2.rectangle(img_bgr, (10, 10), (210, 30), (50, 50, 50), -1)
                cv2.rectangle(img_bgr, (10, 10), (10 + bar_w, 30), (0, 200, 100), -1)
                cv2.putText(img_bgr, f"{int(progress*100)}%",
                            (220, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                if pred:
                    # 인식 결과를 영어 라틴 문자로 표기하면 cv2 깨짐 없이 표시 가능
                    # 한글은 별도 Streamlit 컴포넌트로 표시
                    cv2.putText(img_bgr, f"DETECTED  {conf:.0%}",
                                (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 100), 2)

                return av.VideoFrame.from_ndarray(img_bgr, format="bgr24")

        # ── UI ────────────────────────────────────────────
        st.info(
            "웹캠으로 수어 동작을 60프레임 수집한 뒤 인식합니다.  \n"
            "상단 프로그레스바가 100%가 되면 예측 결과가 표시됩니다."
        )

        ctx = webrtc_streamer(
            key="sign-recognizer",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=SignRecognizer,
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        result_area = st.empty()
        desc_area   = st.empty()

        if ctx.state.playing and ctx.video_processor:
            with ctx.video_processor.lock:
                word = ctx.video_processor.prediction
                conf = ctx.video_processor.confidence

            if word:
                result_area.metric("인식된 수어", word, f"{conf:.0%}")

                matches = df[df["word"].str.contains(word, na=False, regex=False)]
                if not matches.empty:
                    row = matches.iloc[0]
                    desc_area.markdown(
                        f"**수형 설명:** {row['description']}"
                        if row["description"] else ""
                    )
            else:
                result_area.info("수어 동작을 카메라 앞에서 수행하세요.")

    except ImportError as e:
        st.warning(f"`streamlit-webrtc` 또는 `av` 패키지를 찾을 수 없습니다: {e}")
        st.code("pip install streamlit-webrtc av", language="bash")

        # ── 대안: camera_input (단일 프레임) ─────────────
        st.divider()
        st.subheader("대안: 사진 기반 관절 감지")
        st.info("웹캠 사진을 찍어 손·몸통 관절 감지 결과를 확인합니다. (LSTM 인식 불가)")

        img_file = st.camera_input("수어 동작 촬영")
        if img_file:
            from PIL import Image
            import mediapipe as mp
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions

            img_np = np.array(Image.open(img_file).convert("RGB"))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_np)

            pose_opts = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(POSE_TASK)),
                running_mode=vision.RunningMode.IMAGE,
            )
            hand_opts = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(HAND_TASK)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=2,
            )
            with (
                vision.PoseLandmarker.create_from_options(pose_opts) as pd_,
                vision.HandLandmarker.create_from_options(hand_opts) as hd_,
            ):
                pose_res = pd_.detect(mp_img)
                hand_res = hd_.detect(mp_img)

            n_hands = len(hand_res.hand_landmarks)
            n_pose  = 1 if pose_res.pose_landmarks else 0
            st.metric("감지된 손", f"{n_hands}개")
            st.metric("몸통 자세", "감지됨" if n_pose else "없음")
            st.warning("단일 프레임으로는 LSTM 인식이 불가합니다. 60프레임 연속 동작이 필요합니다.")
