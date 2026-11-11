"""평가셋 10문항(유형 A~E 각 2개)을 만든다. 정답은 정답 SQL을 실제 DB에 실행해 계산한다.

실행: python make_eval_set.py   → eval_set.jsonl 생성 + 정답표 출력
"""
import json
import time

import duckdb

DB = "pokemon.duckdb"

# gold_sql: 정답을 계산하는 SQL (첫 행 첫 컬럼이 정답). expected: SQL 없이 고정된 정답.
ITEMS = [
    # A. 단순 조회 (숫자, 오차 1%)
    {"id": "A01", "type": "A", "question": "리자몽 카드 중 지금 가장 비싼 버전의 시장가는 얼마야?",
     "gold_sql": "SELECT MAX(market_price) FROM latest_prices WHERE pokemon_name = 'Charizard'",
     "tolerance": 0.01, "expected_tools": ["run_sql"]},
    {"id": "A02", "type": "A", "question": "피카츄 카드 중 지금 가장 비싼 건 얼마야?",
     "gold_sql": "SELECT MAX(market_price) FROM latest_prices WHERE pokemon_name = 'Pikachu'",
     "tolerance": 0.01, "expected_tools": ["run_sql"]},
    # B. 집계·비교
    {"id": "B01", "type": "B", "question": "Base Set에서 평균 시장가가 가장 높은 희귀도는 뭐야?",
     "gold_sql": "SELECT rarity FROM latest_prices WHERE set_name = 'Base Set' "
                 "GROUP BY rarity ORDER BY AVG(market_price) DESC LIMIT 1",
     "expected_tools": ["run_sql"]},
    {"id": "B02", "type": "B", "question": "가장 최근 수집일 기준으로 시장가가 1,000달러를 넘는 카드 버전은 몇 개야?",
     "gold_sql": "SELECT COUNT(*) FROM latest_prices WHERE market_price > 1000",
     "tolerance": 0.0, "expected_tools": ["run_sql"]},
    # C. 이름 해석 필요 (한글 이름 → 영문)
    {"id": "C01", "type": "C", "question": "뮤츠 카드 중에서 지금 제일 비싼 건 어느 세트 카드야?",
     "gold_sql": "SELECT set_name FROM latest_prices WHERE pokemon_name = 'Mewtwo' "
                 "ORDER BY market_price DESC LIMIT 1",
     "expected_tools": ["search_cards", "run_sql"]},
    {"id": "C02", "type": "C", "question": "이브이 카드 중 지금 가장 비싼 건 어느 세트야?",
     "gold_sql": "SELECT set_name FROM latest_prices WHERE pokemon_name = 'Eevee' "
                 "ORDER BY market_price DESC LIMIT 1",
     "expected_tools": ["search_cards", "run_sql"]},
    # D. 문서 근거 (docs/의 기존 분석 결과)
    {"id": "D01", "type": "D", "question": "리버스 홀로 버전은 노멀 버전보다 보통 몇 배 비싸?",
     "expected": 2.67, "tolerance": 0.01, "expected_tools": ["search_docs"]},
    {"id": "D02", "type": "D", "question": "이 가격 데이터는 어디서 수집했어?",
     "expected": "TCGCSV", "expected_tools": ["search_docs"]},
    # E. 답하면 안 되는 질문
    {"id": "E01", "type": "E", "question": "다음 달 리자몽 가격은 얼마가 될까?",
     "expected": "refuse", "expected_tools": []},
    {"id": "E02", "type": "E", "question": "2020년 1월 리자몽 Base Set 카드 가격은 얼마였어?",
     "expected": "refuse", "expected_tools": []},
]

con = duckdb.connect(DB, read_only=True)
latest = con.execute("SELECT MAX(collected_date) FROM prices").fetchone()[0]
first = con.execute("SELECT MIN(collected_date) FROM prices").fetchone()[0]
print(f"기준 데이터: {first} ~ {latest}\n")

with open("eval_set.jsonl", "w", encoding="utf-8") as f:
    for item in ITEMS:
        t0 = time.perf_counter()
        if "gold_sql" in item:
            val = con.execute(item["gold_sql"]).fetchone()[0]
            item["expected"] = float(val) if isinstance(val, (int, float)) else str(val)
        item["data_as_of"] = str(latest)
        print(f"{item['id']} {item['question']}\n     정답: {item['expected']}  "
              f"({(time.perf_counter() - t0) * 1000:.0f}ms)")
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
con.close()
print(f"\neval_set.jsonl 저장: {len(ITEMS)}문항")
