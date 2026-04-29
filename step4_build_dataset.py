"""
Step 4: 최종 학습 데이터셋 생성
- 입력: 한국어 단어
- 출력: sign_id별 frame-by-frame 관절 시퀀스
- 포맷: 아바타 엔진에 맞게 조정 가능
"""
import json
import csv
from pathlib import Path

POSE_DIR = Path("collected_data/pose_data")
CSV_PATH = "문화체육관광부 국립국어원_한국수어사전_한국어대응표현_20240909.csv"
OUTPUT_PATH = Path("collected_data/dataset.json")


def load_csv(path: str) -> dict[str, str]:
    """sign_id → word 매핑"""
    mapping = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sign_id = str(row.get("sign", "")).strip()
            word = row.get("word", "").strip()
            mapping[sign_id] = word
    return mapping


sign_to_word = load_csv(CSV_PATH)
dataset = []

for pose_file in POSE_DIR.glob("*.json"):
    sign_id = pose_file.stem
    word = sign_to_word.get(sign_id, "알수없음")

    with open(pose_file) as f:
        pose_data = json.load(f)

    dataset.append({
        "word": word,
        "sign_id": sign_id,
        "frame_count": pose_data["frame_count"],
        "fps": pose_data["fps"],
        "frames": pose_data["frames"],
    })

# 단어 기준으로 정렬
dataset.sort(key=lambda x: x["word"])

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(dataset, f, ensure_ascii=False, indent=2)

print(f"데이터셋 완성: {len(dataset)}개 수어")
print(f"저장 위치: {OUTPUT_PATH}")
print("\n샘플:")
for item in dataset[:3]:
    print(f"  {item['word']} → sign_id={item['sign_id']}, {item['frame_count']}프레임")
