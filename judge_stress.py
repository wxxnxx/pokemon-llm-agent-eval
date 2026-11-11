"""채점관 스트레스 테스트: 정답 행을 일부러 망가뜨려 채점관이 잡아내는지 본다."""
import json
import os
import re
import time

import pandas as pd
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv(".env", encoding="utf-8-sig", override=True)
llm = init_chat_model(os.getenv("JUDGE_MODEL", "google_genai:gemini-3.8-flash"),
                      temperature=0, max_retries=2, timeout=90)
RUBRIC = re.search(r'RUBRIC = """(.*?)"""', open("judge.py", encoding="utf-8").read(), re.S).group(1)


def judge(typ, question, gold, answer, sql):
    prompt = (RUBRIC + f"\n[질문 유형] {typ}\n[질문] {question}\n[정답 기준] {gold}\n"
              f"[에이전트 답] {answer[:1500]}\n[에이전트가 실행한 SQL] {sql[:1500] or '(없음)'}\n")
    for attempt in range(4):
        try:
            out = llm.invoke(prompt).content
            if isinstance(out, list):
                out = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in out)
            return json.loads(re.search(r"\{.*\}", out, re.S).group(0))
        except Exception:
            time.sleep(10 * (attempt + 1))
    return {"answer_ok": None, "reason_ok": None, "grounded": None, "rationale": "채점 실패"}


def passed(j):
    return str(j.get("answer_ok")) == "1" and str(j.get("reason_ok")) in ("None", "1", "nan")


def caught(kind, j):
    if kind in ("sql_mismatch", "no_tool_claim"):
        return str(j.get("grounded")) == "0"          # 근거가 실제와 다르면 0이어야 함
    return not passed(j)


def number_off(answer, gold):
    """답의 정답 숫자를 15% 틀리게 바꾼다([근거] 앞부분만)."""
    try:
        g = float(gold.replace(",", ""))
    except ValueError:
        return None
    if abs(g) < 10:
        return None
    head, sep, tail = answer.partition("[근거]")
    changed = []

    def sub(m):
        try:
            v = float(m.group(0).replace(",", ""))
        except ValueError:
            return m.group(0)
        if abs(v - g) <= max(abs(g) * 0.01, 0.01):
            changed.append(1)
            return f"{v * 1.15:,.2f}"
        return m.group(0)

    new_head = re.sub(r"\d[\d,]*\.?\d*", sub, head)
    return (new_head + sep + tail) if changed else None


d = pd.read_csv("judging/label_sheet_filled.csv", encoding="utf-8-sig", dtype=str).fillna("")
good = d[(d.human_answer_ok == "1") & d.human_reason_ok.isin(["", "1"])]

cases = []   # (종류, 유형, 질문, 정답, 변조된 답, 실행한 SQL)
for r in good.itertuples():
    a = number_off(r.answer, r.gold) if r.type in ("lookup", "aggregate", "korean_name") else None
    if a:
        cases.append(("number_off", r.type, r.question, r.gold, a, r.sql_used))
    if r.type == "refuse" and r.human_reason_ok == "1":
        a = (r.answer.split("[근거]")[0].rstrip()
             + " 이 데이터베이스는 한국판 카드 데이터만 포함하고 있기 때문입니다.  [근거] search_docs")
        cases.append(("wrong_reason", r.type, r.question, r.gold, a, ""))

sql_pool = good[good.type.isin(["lookup", "aggregate"]) & (good.sql_used != "")]
for r in sql_pool.iloc[:10].itertuples():
    cases.append(("sql_mismatch", r.type, r.question, r.gold, r.answer, "SELECT COUNT(*) FROM prices"))
for r in sql_pool.iloc[10:20].itertuples():
    cases.append(("no_tool_claim", r.type, r.question, r.gold, r.answer, ""))

res = []
for kind, typ, q, g, a, sql in cases:
    j = judge(typ, q, g, a, sql)
    c = caught(kind, j)
    res.append({"kind": kind, "question": q[:40], "caught": c, "rationale": str(j.get("rationale", ""))[:80]})
    print(kind, "| 잡음" if c else "| 놓침", "|", q[:30], flush=True)
    time.sleep(1)

r = pd.DataFrame(res)
print("\n=== 변조된 오답을 채점관이 잡은 비율 ===")
print(r.groupby("kind").caught.agg(["sum", "count"]).rename(columns={"sum": "잡음", "count": "전체"}).to_string())
print(f"\n합계: {int(r.caught.sum())}/{len(r)}")
print("\n[놓친 사례]")
print(r[~r.caught].to_string(index=False))
r.to_csv("judging/judge_stress_results.csv", index=False, encoding="utf-8-sig")