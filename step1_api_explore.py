"""
Step 1: API 응답 구조 파악
- 무슨 데이터가 오는지 확인 (영상 URL? 이미지? 설명?)
- 이 결과에 따라 학습 파이프라인 결정
"""
import requests
import json
import csv

API_KEY = "4d08514d-17a0-42c1-8a64-6c0a5b42d015"
BASE_URL = "https://api.kcisa.kr/openapi/service/rest/meta13/getCTE01701"

# CSV에서 sign 번호(표제어 번호)도 같이 로드
def load_csv_data(path):
    entries = []
    with open(path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append(row)
    return entries

entries = load_csv_data(
    "문화체육관광부 국립국어원_한국수어사전_한국어대응표현_20240909.csv"
)

# 테스트: 첫 3개만
for entry in entries[:3]:
    word = entry.get("word", "")
    sign_id = entry.get("sign", "")

    print(f"\n{'='*50}")
    print(f"단어: {word} | sign_id: {sign_id}")

    # 방법 A: 단어로 검색
    resp_by_word = requests.get(BASE_URL, params={
        "serviceKey": API_KEY,
        "word": word,
        "type": "json",
    })
    print(f"\n[단어 검색] status: {resp_by_word.status_code}")
    print(resp_by_word.text[:800])

    # 방법 B: sign 번호로 직접 조회 (API가 지원하면)
    resp_by_id = requests.get(BASE_URL, params={
        "serviceKey": API_KEY,
        "signId": sign_id,
        "type": "json",
    })
    print(f"\n[ID 검색] status: {resp_by_id.status_code}")
    print(resp_by_id.text[:800])
