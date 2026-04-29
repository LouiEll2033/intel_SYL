"""
Step 2: 한국수어사전 전체 영상 수집
- API: 문화공공데이터광장 (총 3753개)
- 페이지네이션으로 전체 수집
- subDescription = MP4 영상 URL
- url 필드에서 origin_no 추출 → 파일명으로 사용
"""
import requests
import re
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

API_KEY = "4d08514d-17a0-42c1-8a64-6c0a5b42d015"
BASE_URL = "https://api.kcisa.kr/openapi/service/rest/meta13/getCTE01701"
ROWS_PER_PAGE = 100

VIDEO_DIR = Path("collected_data/videos")
INDEX_FILE = Path("collected_data/sign_index.json")
VIDEO_DIR.mkdir(parents=True, exist_ok=True)


def fetch_page(page_no: int) -> tuple[int, list[dict]]:
    resp = requests.get(BASE_URL, params={
        "serviceKey": API_KEY,
        "numOfRows": ROWS_PER_PAGE,
        "pageNo": page_no,
    }, timeout=15)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)

    total_el = root.find(".//totalCount")
    total = int(total_el.text) if total_el is not None else 0

    items = []
    for item in root.findall(".//item"):
        entry = {child.tag: (child.text or "").strip() for child in item}
        # url 필드에서 origin_no 추출
        url = entry.get("url", "")
        m = re.search(r"origin_no=(\d+)", url)
        entry["origin_no"] = m.group(1) if m else ""
        items.append(entry)

    return total, items


def download_video(url: str, save_path: Path) -> bool:
    if save_path.exists():
        return True
    try:
        resp = requests.get(url, timeout=60, stream=True)
        resp.raise_for_status()
        with open(save_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except Exception as e:
        print(f"  [ERROR] {save_path.name}: {e}")
        return False


# 1. 전체 인덱스 구성 (이미 있으면 스킵)
sign_index = {}
if INDEX_FILE.exists():
    with open(INDEX_FILE, encoding="utf-8") as f:
        sign_index = json.load(f)
    print(f"기존 인덱스 로드: {len(sign_index)}개")
else:
    print("전체 인덱스 수집 중...")
    total, _ = fetch_page(1)
    total_pages = (total + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
    print(f"총 {total}개 / {total_pages}페이지")

    for page in range(1, total_pages + 1):
        _, items = fetch_page(page)
        for item in items:
            origin_no = item.get("origin_no", "")
            if origin_no:
                sign_index[origin_no] = {
                    "title": item.get("title", ""),
                    "video_url": item.get("subDescription", ""),
                    "thumb_url": item.get("referenceIdentifier", ""),
                    "page_url": item.get("url", ""),
                }
        print(f"  페이지 {page}/{total_pages} 완료 ({len(sign_index)}개)")
        time.sleep(0.2)

    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(sign_index, f, ensure_ascii=False, indent=2)
    print(f"\n인덱스 저장 완료: {INDEX_FILE}")

# 2. 영상 다운로드
print(f"\n영상 다운로드 시작 (총 {len(sign_index)}개)...")
downloaded, skipped, failed = 0, 0, 0

for i, (origin_no, info) in enumerate(sign_index.items()):
    video_url = info.get("video_url", "")
    if not video_url.endswith(".mp4"):
        failed += 1
        continue

    video_path = VIDEO_DIR / f"{origin_no}.mp4"
    if video_path.exists():
        skipped += 1
        continue

    ok = download_video(video_url, video_path)
    if ok:
        downloaded += 1
    else:
        failed += 1

    if (i + 1) % 50 == 0:
        print(f"  [{i+1}/{len(sign_index)}] 다운로드={downloaded}, 스킵={skipped}, 실패={failed}")

    time.sleep(0.05)

print(f"\n완료: 다운로드={downloaded}, 스킵={skipped}, 실패={failed}")
print(f"영상 파일: {len(list(VIDEO_DIR.glob('*.mp4')))}개")
