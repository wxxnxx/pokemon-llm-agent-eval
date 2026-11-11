"""LLM 없이 툴 4개만 실행해 데이터 쪽 속도와 결과를 확인한다."""
import time
import agent as a

checks = [
    ("search_cards", a.search_cards, {"name": "리자몽"}),
    ("get_schema", a.get_schema, {}),
    ("run_sql", a.run_sql, {"sql": "SELECT card_name, set_name, variant, market_price FROM latest_prices "
                                   "WHERE pokemon_name = 'Charizard' ORDER BY market_price DESC LIMIT 3"}),
    ("search_docs", a.search_docs, {"query": "Reverse Holo가 왜 비싸?"}),
]
for name, fn, args in checks:
    t0 = time.perf_counter()
    out = fn.invoke(args)
    print(f"[{name}] {time.perf_counter() - t0:.3f}초")
    print("   ", str(out)[:300].replace("\n", " "))
