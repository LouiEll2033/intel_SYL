"""
수어 LSTM 분류기 학습

입력: keypoints/*.npy  shape=(frames, 75, 3)
출력: 수어 단어 분류

저장:
  sign_lstm.pth       ← PyTorch 모델 가중치
  sign_lstm_meta.json ← 레이블/설정 정보

주의: .glb 는 3D 아바타 포맷으로 ML 가중치 저장 불가
      PyTorch 표준 포맷(.pth)으로 저장합니다.

실행 전: pip install torch scikit-learn numpy
"""
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

# ── 설정 ──────────────────────────────────────────────────
KEYPOINTS_DIR = Path("keypoints")
MODEL_PATH    = Path("sign_lstm.pth")
META_PATH     = Path("sign_lstm_meta.json")

SEQ_LEN    = 60      # 고정 시퀀스 길이 (프레임)
INPUT_DIM  = 75 * 3  # 225 (관절 75개 × xyz)
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT    = 0.3
EPOCHS     = 50
BATCH_SIZE = 32
LR         = 1e-3
TEST_RATIO = 0.2


# ── 데이터 로드 ───────────────────────────────────────────
def load_dataset(demo: bool = False):
    """
    실제 npy 파일 로드. 없으면 demo=True 로 가짜 데이터 생성.
    반환: X (N, SEQ_LEN, INPUT_DIM), labels (N,)
    """
    npy_files = sorted(KEYPOINTS_DIR.glob("*.npy"))

    if not npy_files or demo:
        print("[DEMO] 실제 npy 없음 → 테스트용 가짜 데이터 생성")
        demo_words = ["안녕하세요", "감사합니다", "괜찮아요", "사랑해요",
                      "미안해요", "도와주세요", "좋아요", "싫어요"]
        samples_per_word = 20
        X, labels = [], []
        for word in demo_words:
            for _ in range(samples_per_word):
                frames = np.random.randn(SEQ_LEN, 75, 3).astype(np.float32)
                X.append(frames.reshape(SEQ_LEN, INPUT_DIM))
                labels.append(word)
        return np.array(X, dtype=np.float32), np.array(labels)

    X, labels = [], []
    for npy_path in npy_files:
        word = npy_path.stem
        arr  = np.load(npy_path).astype(np.float32)  # (frames, 75, 3)

        if arr.ndim == 3:
            arr = arr.reshape(len(arr), -1)           # (frames, 225)

        # 길이 맞추기: 패딩 or 트리밍
        if len(arr) >= SEQ_LEN:
            arr = arr[:SEQ_LEN]
        else:
            pad = np.zeros((SEQ_LEN - len(arr), INPUT_DIM), dtype=np.float32)
            arr = np.vstack([arr, pad])

        X.append(arr)
        labels.append(word)

    return np.array(X, dtype=np.float32), np.array(labels)


# ── 모델 정의 ─────────────────────────────────────────────
class SignLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int,
                 num_layers: int, num_classes: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)        # (B, T, H)
        return self.head(out[:, -1]) # 마지막 타임스텝


# ── 학습 루프 ─────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = total_correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss   = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss    += loss.item() * len(xb)
        total_correct += (logits.argmax(1) == yb).sum().item()
        total         += len(xb)
    return total_loss / total, total_correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = total_correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss   = criterion(logits, yb)
        total_loss    += loss.item() * len(xb)
        total_correct += (logits.argmax(1) == yb).sum().item()
        total         += len(xb)
    return total_loss / total, total_correct / total


# ── 메인 ──────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"디바이스: {device}")

    # 1. 데이터 로드
    npy_count = len(list(KEYPOINTS_DIR.glob("*.npy")))
    X, labels = load_dataset(demo=(npy_count == 0))
    print(f"데이터: {len(X)}개 샘플 / {len(set(labels))}개 단어\n")

    # 2. 레이블 인코딩
    le = LabelEncoder()
    y  = le.fit_transform(labels)
    num_classes = len(le.classes_)

    # 3. Train / Test 분리
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_RATIO, random_state=42, stratify=y
    )

    tr_ds = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.long))
    te_ds = TensorDataset(torch.tensor(X_te), torch.tensor(y_te, dtype=torch.long))
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True)
    te_loader = DataLoader(te_ds, batch_size=BATCH_SIZE)

    # 4. 모델 / 옵티마이저
    model     = SignLSTM(INPUT_DIM, HIDDEN_DIM, NUM_LAYERS,
                         num_classes, DROPOUT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"모델 파라미터: {total_params:,}개\n")
    print(f"{'에폭':>5}  {'학습손실':>8}  {'학습정확':>8}  {'검증손실':>8}  {'검증정확':>8}")
    print("─" * 50)

    best_val_acc = 0.0
    best_state   = None

    # 5. 학습
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_epoch(model, tr_loader, optimizer, criterion, device)
        va_loss, va_acc = eval_epoch(model, te_loader,  criterion, device)
        scheduler.step()

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

        marker = " ★" if va_acc == best_val_acc else ""
        print(f"{epoch:>5}  {tr_loss:>8.4f}  {tr_acc:>7.1%}  "
              f"{va_loss:>8.4f}  {va_acc:>7.1%}{marker}")

    # 6. 저장
    model.load_state_dict(best_state)
    torch.save({
        "model_state": best_state,
        "config": {
            "input_dim":   INPUT_DIM,
            "hidden_dim":  HIDDEN_DIM,
            "num_layers":  NUM_LAYERS,
            "dropout":     DROPOUT,
            "num_classes": num_classes,
            "seq_len":     SEQ_LEN,
        },
    }, MODEL_PATH)

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "classes":    le.classes_.tolist(),
            "seq_len":    SEQ_LEN,
            "input_dim":  INPUT_DIM,
            "num_classes": num_classes,
        }, f, ensure_ascii=False, indent=2)

    # 7. 최종 결과
    print("\n" + "═" * 50)
    print(f"  최고 검증 정확도 : {best_val_acc:.1%}")
    print(f"  분류 단어 수     : {num_classes}개")
    print(f"  모델 저장        : {MODEL_PATH}")
    print(f"  메타 저장        : {META_PATH}")
    print("═" * 50)

    # 혼동행렬 (단어 수 10개 이하일 때만 출력)
    if num_classes <= 10:
        model.eval()
        all_pred, all_true = [], []
        with torch.no_grad():
            for xb, yb in te_loader:
                all_pred.extend(model(xb.to(device)).argmax(1).cpu().tolist())
                all_true.extend(yb.tolist())
        print("\n[단어별 정확도]")
        from collections import defaultdict
        per_class: dict = defaultdict(lambda: [0, 0])
        for p, t in zip(all_pred, all_true):
            per_class[t][1] += 1
            if p == t:
                per_class[t][0] += 1
        for idx, word in enumerate(le.classes_):
            c, n = per_class[idx]
            bar = "█" * int(c / n * 10) if n else ""
            print(f"  {word:<12} {c}/{n}  {bar}")


if __name__ == "__main__":
    main()
