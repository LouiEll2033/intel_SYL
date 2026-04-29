"""
문화공공데이터광장 한국수어사전 API → 영상 URL 수집
저장 결과: sign_video_urls.json

필드 구조:
  title           → 한국어 단어
  subDescription  → MP4 영상 URL
  referenceIdentifier → 썸네일 이미지 URL
  url             → 사전 페이지 URL (origin_no 포함)
"""
import requests
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

API_KEY = "4d08514d-17a0-42c1-8a64-6c0a5b42d015"
BASE_URL = "https://api.kcisa.kr/openapi/service/rest/meta13/getCTE01701"
ROWS_PER_PAGE = 100
OUTPUT_FILE = Path("sign_video_urls.json")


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
        m = re.search(r"origin_no=(\d+)", entry.get("url", ""))
        entry["origin_no"] = m.group(1) if m else ""

        items.append(entry)

    return total, items


def collect_all() -> dict[str, dict]:
    print("수집 시작...")

    total, first_items = fetch_page(1)
    if total == 0:
        print("[ERROR] 결과 없음. API 키를 확인하세요.")
        return {}

    total_pages = (total + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
    print(f"총 {total}개 / {total_pages}페이지")

    all_items = first_items
    for page in range(2, total_pages + 1):
        _, items = fetch_page(page)
        all_items.extend(items)
        print(f"  페이지 {page}/{total_pages} ({len(all_items)}개 수집)")
        time.sleep(0.2)

    # {단어: {video_url, image_url, origin_no}} 딕셔너리 구성
    result: dict[str, dict] = {}
    for item in all_items:
        word = item.get("title", "").strip()
        video_url = item.get("subDescription", "").strip()
        image_url = item.get("referenceIdentifier", "").strip()
        origin_no = item.get("origin_no", "")

        if not word or not video_url:
            continue

        result[word] = {
            "video_url": video_url,
            "image_url": image_url,
            "origin_no": origin_no,
        }

    return result


def main():
    sign_data = collect_all()

    if not sign_data:
        return

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(sign_data, f, ensure_ascii=False, indent=2)

    print(f"\n저장 완료: {OUTPUT_FILE}")
    print(f"총 {len(sign_data)}개 수어 항목")

    print("\n[샘플 5개]")
    for word, info in list(sign_data.items())[:5]:
        print(f"  단어: {word}")
        print(f"  영상: {info['video_url'][:70]}")
        print()


if __name__ == "__main__":
    main()
