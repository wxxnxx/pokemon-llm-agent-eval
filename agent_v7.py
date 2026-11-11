"""포켓몬 카드 가격 질의 에이전트 (LangGraph + DuckDB + 간단한 RAG)

실행 전 확인할 것
1. 아래 CONFIG의 DB 경로, 테이블/컬럼 이름을 내 데이터에 맞게 바꾼다.
2. 사용할 모델의 API 키를 환경변수로 넣는다.
   예) ANTHROPIC_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY
3. docs/ 폴더에 RAG용 마크다운 문서를 넣는다.

실행: python agent.py  (터미널에서 대화)
"""

import os
import re
import glob
import json
import threading
import time
import functools
from datetime import datetime

import duckdb
from dotenv import load_dotenv
from rapidfuzz import process, fuzz
from rank_bm25 import BM25Okapi
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.rate_limiters import InMemoryRateLimiter
LLM_RPM = float(os.getenv("LLM_RPM", "0"))   # 분당 호출 상한. 0이면 제한 없음
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"),
            encoding="utf-8-sig", override=True)  # 같은 폴더의 .env를 읽는다 (메모장 BOM도 처리)

# ---------------------------------------------------------------------------
# CONFIG: 내 데이터 구조에 맞게 수정
# ---------------------------------------------------------------------------
DB_PATH = os.getenv("DB_PATH", "pokemon.duckdb")   # 뷰를 만들어 둔 DuckDB 파일
MODEL = os.getenv("MODEL", "google_genai:gemini-3.8-flash")  # .env의 MODEL 값이 우선
CARDS_TABLE = "cards"      # setup_db.py가 만든 테이블 (card_id, card_name, pokemon_name, rarity, set_name ...)
PRICES_TABLE = "prices"    # setup_db.py가 만든 테이블 (card_id, variant, market_price, collected_date ...)
LATEST_VIEW = "latest_prices"  # 최신 수집일 가격 + 카드 정보
DOCS_DIR = "docs"          # RAG 문서 폴더 (*.md)
SQL_TIMEOUT_SEC = 10
SQL_MAX_ROWS = 50
NAME_MATCH_THRESHOLD = 70  # search_cards 유사도 기준 (0~100)
LLM_TIMEOUT_SEC = float(os.getenv("LLM_TIMEOUT_SEC", "30"))  # v1: 60, v2: 30
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))      # v1: 1,  v2: 2
METRICS_LOG = "metrics_log.jsonl"  # 질문마다 측정값을 한 줄씩 누적 기록

# 한글/별칭 → 영문 카드명 매핑. 오류 분석에서 E2(이름 해석 실패)가 많으면 여기를 늘린다.
ALIASES = {
    "리자몽": "Charizard",
    "피카츄": "Pikachu",
    "뮤츠": "Mewtwo",
    "이브이": "Eevee",
    "루기아": "Lugia",
}
try:
    with open("ko_names.json", encoding="utf-8") as _f:
        KO_NAMES = json.load(_f)
except FileNotFoundError:
    KO_NAMES = {}
# ---------------------------------------------------------------------------
# 데이터 연결 (읽기 전용)
# ---------------------------------------------------------------------------
con = duckdb.connect(DB_PATH, read_only=True)
DATA_MIN, DATA_MAX = con.execute(
    "SELECT MIN(collected_date), MAX(collected_date) FROM prices").fetchone()
_card_rows = con.execute(
    f"SELECT DISTINCT card_id, card_name, set_name, rarity FROM {CARDS_TABLE}"
).fetchall()
_card_names = [r[1] or "" for r in _card_rows]


# ---------------------------------------------------------------------------
# RAG: docs/*.md를 문단 단위로 잘라 BM25로 검색
# 한국어 형태소 분석 없이도 동작하도록 공백 단어 + 글자 2-gram을 함께 쓴다.
# ---------------------------------------------------------------------------
def _tokenize(text: str) -> list[str]:
    text = text.lower()
    words = re.findall(r"[0-9a-z가-힣]+", text)
    bigrams = [w[i:i + 2] for w in words for i in range(len(w) - 1)]
    return words + bigrams


_chunks: list[dict] = []
for path in sorted(glob.glob(os.path.join(DOCS_DIR, "*.md"))):
    with open(path, encoding="utf-8") as f:
        for para in re.split(r"\n\s*\n", f.read()):
            para = para.strip()
            if len(para) > 20:
                _chunks.append({"source": os.path.basename(path), "text": para})

_bm25 = BM25Okapi([_tokenize(c["text"]) for c in _chunks]) if _chunks else None



# ---------------------------------------------------------------------------
# 측정: 툴마다 실행 시간과 실패 여부를 기록한다 (ask()가 질문마다 초기화)
# ---------------------------------------------------------------------------
_TOOL_LOG: list = []


def _timed(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        failed = isinstance(out, str) and out.startswith(("SQL 오류", "거부", "'"))
        _TOOL_LOG.append({"tool": fn.__name__, "sec": round(time.perf_counter() - t0, 4),
                          "failed": failed})
        return out
    return wrapper

# ---------------------------------------------------------------------------
# 툴 4개. docstring이 곧 모델에게 주는 툴 설명이므로, 역할이 겹치지 않게 쓴다.
# ---------------------------------------------------------------------------
@tool
@_timed
def search_cards(name: str) -> str:
    """사용자가 말한 카드 이름(한글, 별칭, 오타 포함)을 실제 카드 ID 후보로 바꾼다.
    카드 이름이 질문에 나오면 SQL을 쓰기 전에 반드시 먼저 호출한다.
    한글 포켓몬 이름이면 영문 pokemon_name을 함께 알려준다.
    결과: 후보 최대 5개 (card_id, name, set_name, rarity, score). 후보가 없으면 그렇게 알려준다."""
    key = name.strip()
    en = KO_NAMES.get(key) or ALIASES.get(key)
    query = en or key
    matches = process.extract(query, _card_names, scorer=fuzz.WRatio, limit=15)
    seen, out = set(), []
    for _, score, idx in matches:
        if score < NAME_MATCH_THRESHOLD:
            continue
        card_id, cname, set_name, rarity = _card_rows[idx]
        if card_id in seen:
            continue
        seen.add(card_id)
        out.append({"card_id": card_id, "name": cname, "set_name": set_name,
                    "rarity": rarity, "score": round(score, 1)})
        if len(out) == 5:
            break
    if en:
        return json.dumps({
            "pokemon_name": en,
            "note": f"'{key}'은 pokemon_name='{en}'이다. 이 포켓몬 전체 카드를 묻는 질문은 "
                    f"cards/latest_prices의 pokemon_name = '{en}'으로 조회한다.",
            "candidates": out}, ensure_ascii=False)
    if not out:
        return f"'{name}'에 해당하는 카드 후보 없음. 추측하지 말고 사용자에게 다시 확인할 것."
    return json.dumps(out, ensure_ascii=False)


@tool
@_timed
def get_schema() -> str:
    """사용 가능한 테이블과 컬럼 이름, 타입, 예시값을 알려준다.
    run_sql로 쿼리를 쓰기 전에 컬럼 이름을 모르면 먼저 호출한다."""
    lines = []
    for table in (CARDS_TABLE, PRICES_TABLE, LATEST_VIEW):
        cols = con.execute(f"DESCRIBE {table}").fetchall()
        sample = con.execute(f"SELECT * FROM {table} LIMIT 1").fetchone()
        lines.append(f"[{table}]")
        for i, c in enumerate(cols):
            ex = sample[i] if sample else None
            lines.append(f"  - {c[0]} ({c[1]}) 예: {ex}")
    lines.append(f"관계: {PRICES_TABLE}.card_id = {CARDS_TABLE}.card_id")
    lines.append(f"최신 가격 질문은 {LATEST_VIEW}를 쓰면 조인 없이 바로 조회된다.")
    lines.append("variant 값 예: Normal, Holofoil, Reverse Holofoil, 1st Edition, Unlimited Holofoil")
    return "\n".join(lines)


_ALLOWED = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|copy|export|install|load|pragma|call)\b",
    re.IGNORECASE,
)


@tool
@_timed
def run_sql(sql: str) -> str:
    """DuckDB에서 읽기 전용 SQL(SELECT 또는 WITH) 한 문장을 실행한다.
    가격, 개수, 평균 같은 숫자 질문은 반드시 이 툴의 결과로만 답한다.
    오류가 나면 오류 메시지를 보고 SQL을 고쳐 다시 호출할 수 있다(최대 2회)."""
    sql = sql.strip().rstrip(";")
    if ";" in sql:
        return "거부: SQL은 한 문장만 실행할 수 있다."
    if not _ALLOWED.match(sql) or _FORBIDDEN.search(sql):
        return "거부: SELECT/WITH 읽기 전용 쿼리만 허용된다."

    timer = threading.Timer(SQL_TIMEOUT_SEC, con.interrupt)
    timer.start()
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(SQL_MAX_ROWS + 1)
    except Exception as e:  # 오류 메시지를 그대로 돌려줘 모델이 스스로 고치게 한다
        return f"SQL 오류: {type(e).__name__}: {e}"
    finally:
        timer.cancel()

    truncated = len(rows) > SQL_MAX_ROWS
    rows = rows[:SQL_MAX_ROWS]
    result = {"columns": cols, "rows": [list(map(str, r)) for r in rows],
              "row_count_shown": len(rows), "truncated": truncated}
    return json.dumps(result, ensure_ascii=False)


@tool
@_timed
def search_docs(query: str) -> str:
    """카드 용어(희귀도, Reverse Holo 등), 데이터 출처와 한계, 기존 분석 결과를 문서에서 검색한다.
    숫자 조회가 아니라 개념 설명이나 배경 질문일 때 호출한다.
    결과: 관련 문단 최대 3개와 출처 파일명."""
    if not _bm25:
        return "검색할 문서가 없음."
    scores = _bm25.get_scores(_tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
    hits = [{"source": _chunks[i]["source"], "text": _chunks[i]["text"]}
            for i in ranked if scores[i] > 0]
    if not hits:
        return "문서에 관련 내용 없음."
    return json.dumps(hits, ensure_ascii=False)


TOOLS = [search_cards, get_schema, run_sql, search_docs]

SYSTEM_PROMPT = """너는 포켓몬 카드 가격 데이터 분석 도우미다. 한국어로 답한다.
[데이터 사실]
- 이 데이터는 TCGplayer(TCGCSV)의 영문(미국판) 포켓몬 카드 가격이며 단위는 USD다.
- 한국판·일본판 등 다른 판본의 카드 데이터는 없다. 사용자가 한국어로 질문하는 것과 카드 판본은 무관하다.
- 수집 기간은 {DATA_MIN}부터 {DATA_MAX}까지이고 일부 날짜는 결측이다. DB는 읽기 전용이다.
규칙
1. 질문에 카드 이름이 나오면 먼저 search_cards를 호출한다. 포켓몬 이름만 말한 질문(예: '뮤츠 카드의 평균 시장가')은 되묻지 말고, search_cards가 알려준 pokemon_name으로 그 포켓몬의 모든 카드를 대상으로 계산한다. 특정 한 장(세트나 번호가 필요한 경우)이 모호할 때만 사용자에게 되묻는다.2. 컬럼 이름이 확실하지 않으면 get_schema를 먼저 호출한다.
3. 숫자(가격, 개수, 비율)는 run_sql 결과에 있는 값으로만 답한다. 결과에 없는 숫자를 만들지 않는다.
4. 개념이나 배경 설명은 search_docs 결과를 근거로 답하고 출처 파일명을 밝힌다.
5. 미래 가격 예측처럼 데이터로 답할 수 없는 질문, 또는 수집 기간 밖의 날짜는 "답할 수 없음"과 이유를 말한다. 이 데이터의 수집 기간은 {DATA_MIN}부터 {DATA_MAX}까지다. 질문의 날짜가 이 기간 안이면 반드시 run_sql로 조회하고, 기간 밖일 때만 거절한다. 기간은 위 값으로만 판단하고 기억이나 추측으로 판단하지 않는다.거절 이유는 위 [데이터 사실]이나 툴 결과에서만 든다. 툴을 쓰지 않았다면 [근거]에 "내부 지침" 같은 모호한 표현 대신 "[데이터 사실]"이라고 적는다.
6. prices의 한 행은 (card_id, variant) 단위다. 날짜끼리 비교하거나 JOIN할 때는 card_id와 variant를 함께 맞추고, 답에는 variant도 밝힌다.
7. set_name에는 'ME06: Delta Reign'처럼 접두어가 붙을 수 있다. 세트는 =이 아니라 ILIKE '%이름%'으로 찾는다. 결과가 0건이면 세트 이름이 맞는지 한 번만 확인하고, 이름이 맞으면 그 날짜에 데이터가 없다고 답한다. 같은 SQL을 반복하지 않는다.
8. 개수를 물을 때 단위를 구분한다. "카드 몇 종/몇 장"은 COUNT(DISTINCT card_id), "몇 건/몇 행"은 COUNT(*)로 센다.
9. "없다", "비어 있다", "빠진 날짜가 있다"처럼 부재를 주장할 때는 있는 값을 나열하지 말고, 전체 범위와 비교하는 SQL(예: 날짜 범위를 생성해 차집합)로 확인한다.
10. 답변 마지막 줄에 근거를 붙인다. 형식: [근거] 사용한 툴 / 실행한 SQL 또는 문서 출처"""
SYSTEM_PROMPT = SYSTEM_PROMPT.replace("{DATA_MIN}", str(DATA_MIN)).replace("{DATA_MAX}", str(DATA_MAX))


def build_agent(model_name: str = MODEL):
    kw = {}
    if LLM_RPM > 0:
        kw["rate_limiter"] = InMemoryRateLimiter(
            requests_per_second=LLM_RPM / 60, check_every_n_seconds=0.2, max_bucket_size=1)
    llm = init_chat_model(model_name, temperature=0, max_retries=LLM_MAX_RETRIES,
                          timeout=LLM_TIMEOUT_SEC, **kw)
    return create_react_agent(llm, TOOLS, prompt=SYSTEM_PROMPT, checkpointer=MemorySaver())

def ask(agent, question: str, thread_id: str = "cli", log: bool = True, verbose: bool = False) -> dict:
    """질문 하나를 실행하고 답변, 툴 호출 기록, 측정값(metrics)을 돌려준다 (평가 스크립트에서도 사용)."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 12}
    prev = agent.get_state(config).values.get("messages", [])  # 이전 대화는 측정에서 제외
    _TOOL_LOG.clear()

    t0 = time.perf_counter()
    if verbose:
        print("    [  0.0초] 모델 호출 중...", flush=True)
    # 단계별 진행 상황을 실시간으로 출력한다 (어디서 멈추는지 확인용)
    for update in agent.stream({"messages": [("user", question)]}, config, stream_mode="updates"):
        if not verbose:
            continue
        for node, data in update.items():
            msgs = (data or {}).get("messages", [])
            for m in msgs:
                t = time.perf_counter() - t0
                if m.type == "ai" and getattr(m, "tool_calls", None):
                    names = ", ".join(tc["name"] for tc in m.tool_calls)
                    print(f"    [{t:5.1f}초] 모델 → 툴 요청: {names}", flush=True)
                elif m.type == "ai":
                    print(f"    [{t:5.1f}초] 모델 → 최종 답변 작성 완료", flush=True)
                elif m.type == "tool":
                    preview = str(m.content)[:80].replace("\n", " ")
                    print(f"    [{t:5.1f}초] 툴 {m.name} 결과: {preview}", flush=True)
    state = agent.get_state(config).values
    elapsed = time.perf_counter() - t0

    new_msgs = state["messages"][len(prev):]
    tool_calls, tool_results = [], []
    llm_calls = in_tok = out_tok = 0
    for m in new_msgs:
        if m.type == "ai":
            llm_calls += 1
            usage = getattr(m, "usage_metadata", None) or {}
            in_tok += usage.get("input_tokens", 0)
            out_tok += usage.get("output_tokens", 0)
        for tc in getattr(m, "tool_calls", None) or []:
            tool_calls.append({"name": tc["name"], "args": tc["args"]})
        if m.type == "tool":
            tool_results.append(str(m.content))

    tool_sec = sum(t["sec"] for t in _TOOL_LOG)
    sql_runs = [t for t in _TOOL_LOG if t["tool"] == "run_sql"]
    metrics = {
        "total_sec": round(elapsed, 2),
        "llm_sec": round(elapsed - tool_sec, 2),      # 모델 호출 + 네트워크 대기
        "tool_sec": round(tool_sec, 3),
        "llm_calls": llm_calls,
        "tool_calls": len(_TOOL_LOG),
        "tool_failures": sum(t["failed"] for t in _TOOL_LOG),
        "sql_runs": len(sql_runs),
        "sql_failures": sum(t["failed"] for t in sql_runs),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "tool_detail": list(_TOOL_LOG),
    }
    answer = new_msgs[-1].content if new_msgs else ""
    if isinstance(answer, list):  # 일부 모델은 content를 블록 리스트로 돌려준다
        answer = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in answer)

    if log:
        with open(METRICS_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"),
                                "model": MODEL, "llm_timeout": LLM_TIMEOUT_SEC, "llm_retries": LLM_MAX_RETRIES,
                                "thread": thread_id, "question": question,
                                **{k: v for k, v in metrics.items() if k != "tool_detail"},
                                "tools": [t["tool"] for t in _TOOL_LOG]},
                               ensure_ascii=False) + "\n")
    return {"answer": answer, "tool_calls": tool_calls,
            "tool_results": tool_results, "metrics": metrics}


def format_metrics(m: dict) -> str:
    return (f"  ·{m['total_sec']}초 (모델 {m['llm_sec']}초 / 툴 {m['tool_sec']}초)"
            f" · LLM {m['llm_calls']}회 · 툴 {m['tool_calls']}회(실패 {m['tool_failures']})"
            f" · 토큰 입력 {m['input_tokens']:,} / 출력 {m['output_tokens']:,}")


if __name__ == "__main__":
    agent = build_agent()
    print(f"모델: {MODEL} / 호출 제한 {LLM_TIMEOUT_SEC:.0f}초, 재시도 {LLM_MAX_RETRIES}회 / DB: {DB_PATH} / 문서 조각 {len(_chunks)}개")
    print("질문을 입력하세요 (종료: q)")
    while True:
        q = input("\n> ").strip()
        if q.lower() in {"q", "quit", "exit"}:
            break
        try:
            r = ask(agent, q, verbose=True)
        except Exception as e:  # 요청 제한, 모델 이름 오류 등을 숨기지 않고 보여준다
            print(f"\n[오류] {type(e).__name__}: {str(e)[:500]}")
            continue
        print("\n" + r["answer"])
        print("  ·툴 호출:", " → ".join(t["name"] for t in r["tool_calls"]) or "없음")
        print(format_metrics(r["metrics"]))
