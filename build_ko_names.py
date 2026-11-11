"""한글 포켓몬 이름 → DB의 영문 pokemon_name 대응표(ko_names.json) 생성."""
import csv
import io
import json
import os
import re
import urllib.request

import duckdb

URL = "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/pokemon_species_names.csv"
raw = urllib.request.urlopen(URL, timeout=60).read().decode("utf-8")
ko, en = {}, {}
for r in csv.DictReader(io.StringIO(raw)):
    if r["local_language_id"] == "3":        # 한국어
        ko[r["pokemon_species_id"]] = r["name"]
    elif r["local_language_id"] == "9":      # 영어
        en[r["pokemon_species_id"]] = r["name"]

con = duckdb.connect(os.getenv("DB_PATH", "pokemon_eval.duckdb"), read_only=True)
db_names = [r[0] for r in con.execute(
    "SELECT DISTINCT pokemon_name FROM cards WHERE pokemon_name IS NOT NULL").fetchall()]


def norm(s):
    return re.sub(r"[^0-9a-z]", "", s.lower())


db_map = {norm(n): n for n in db_names}
mapping, unmatched = {}, []
for sid, kname in ko.items():
    ename = en.get(sid)
    if not ename:
        continue
    hit = db_map.get(norm(ename))
    if hit:
        mapping[kname] = hit
    else:
        unmatched.append(f"{kname}({ename})")

with open("ko_names.json", "w", encoding="utf-8") as f:
    json.dump(mapping, f, ensure_ascii=False, indent=0)
print(f"한국어 이름 {len(ko)}종 / DB pokemon_name {len(db_names)}종 / 대응 성공 {len(mapping)}종")
print(f"DB에 없는 종(카드가 없거나 표기가 다름) {len(unmatched)}종, 예: {unmatched[:15]}")
for k in ["루카리오", "레쿠쟈", "갸라도스", "가이오가", "뮤츠", "잠만보", "망나뇽", "팬텀", "뮤", "블래키", "한카리아스"]:
    print(k, "->", mapping.get(k))