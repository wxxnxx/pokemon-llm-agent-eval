"""에이전트용 DuckDB 파일(pokemon.duckdb)을 만든다. 한 번만 실행하면 된다.

필요한 폴더 (팀 프로젝트에서 복사)
  metadata/cards.parquet, metadata/sets.parquet
  historical_prices/2024/*.parquet, 2025/*.parquet, 2026/*.parquet

정규화·중복 제거 규칙은 팀 프로젝트 database.py의 all_prices 뷰와 같다.
2,900만 행을 매 질문마다 다시 읽지 않도록 뷰가 아니라 테이블로 저장한다.

실행: python setup_db.py
"""
from pathlib import Path
import time
import os
import duckdb

BASE = Path(__file__).resolve().parent
DB = BASE / os.getenv("DB_FILE", "pokemon.duckdb")     # 기존 DB = BASE / "pokemon.duckdb" 줄 교체
price_glob = (BASE / "historical_prices" / "*" / "*.parquet").as_posix()
AS_OF = os.getenv("AS_OF")
asof_clause = f"WHERE collected_date <= DATE '{AS_OF}'" if AS_OF else ""
cards_path = (BASE / "metadata" / "cards.parquet").as_posix()
sets_path = (BASE / "metadata" / "sets.parquet").as_posix()

for p in (BASE / "metadata" / "cards.parquet", BASE / "metadata" / "sets.parquet"):
    if not p.is_file():
        raise FileNotFoundError(f"{p} 없음. 팀 프로젝트에서 metadata/ 폴더를 복사할 것.")
if not list((BASE / "historical_prices").glob("*/*.parquet")):
    raise FileNotFoundError("historical_prices/YYYY/*.parquet 없음. 팀 프로젝트에서 복사할 것.")

t0 = time.time()
con = duckdb.connect(str(DB))

con.execute(f"""
CREATE OR REPLACE TABLE cards AS
SELECT c.card_id::BIGINT AS card_id,
       c.card_name,
       c.pokemon_name,
       c.rarity,
       c.set_id::BIGINT  AS set_id,
       s.set_name,
       s.release_date
FROM read_parquet('{cards_path}') c
LEFT JOIN read_parquet('{sets_path}') s USING (set_id)
""")

con.execute(f"""
CREATE OR REPLACE TABLE prices AS
WITH normalized AS (
    SELECT TRY_CAST(card_id AS BIGINT)        AS card_id,
           CAST(variant AS VARCHAR)           AS variant,
           TRY_CAST(market_price AS DOUBLE)   AS market_price,
           TRY_CAST(low_price AS DOUBLE)      AS low_price,
           TRY_CAST(high_price AS DOUBLE)     AS high_price,
           TRY_CAST(collected_date AS DATE)   AS collected_date
    FROM read_parquet('{price_glob}', union_by_name=true)
)
SELECT card_id, variant, market_price, low_price, high_price, collected_date
FROM normalized
{asof_clause}
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY card_id, variant, collected_date
    ORDER BY market_price DESC NULLS LAST
) = 1
""")

# 에이전트가 가장 자주 묻는 "최신 가격"을 미리 뷰로 만들어 SQL 의미 오류(E4)를 줄인다.
con.execute("""
CREATE OR REPLACE VIEW latest_prices AS
SELECT p.card_id, c.card_name, c.pokemon_name, c.rarity, c.set_name,
       p.variant, p.market_price, p.collected_date
FROM prices p
JOIN cards c USING (card_id)
WHERE p.collected_date = (SELECT MAX(collected_date) FROM prices)
""")

n_prices = con.execute("SELECT COUNT(*) FROM prices").fetchone()[0]
n_cards = con.execute("SELECT COUNT(*) FROM cards").fetchone()[0]
d_min, d_max, n_days = con.execute(
    "SELECT MIN(collected_date), MAX(collected_date), COUNT(DISTINCT collected_date) FROM prices"
).fetchone()
con.close()

print(f"완료 ({time.time() - t0:.0f}초): prices {n_prices:,}행, cards {n_cards:,}행")
print(f"수집 기간: {d_min} ~ {d_max} ({n_days}일)")
