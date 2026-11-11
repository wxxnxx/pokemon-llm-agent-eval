"""LLM 채점관: label_sheet_filled.csv의 답을 채점하고 사람 판정·자동 힌트와 비교한다."""
import json
import os
import re
import time

import pandas as pd
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv(".env", encoding="utf-8-sig", override=True)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "google_genai:gemini-3.8-flash")   # 에이전트(3.1-flash-lite)와 다른 모델
llm = init_chat_model(JUDGE_MODEL, temperature=0, max_retries=2, timeout=90)

RUBRIC = """너는 채점관이다. 에이전트의 답이 정답 기준과 같은지 판정한다.

[참고 사실 - 이유가 맞는지 검증할 때만 사용]
- 이 데이터는 TCGCSV(TCGplayer)의 영문(미국판) 카드 가격이다. 한국판·일본판 데이터는 없다.
- 수집 기간은 2024-02-08부터 2026-11-09까지이고, 그 사이 일부 날짜(약 21일)는 결측이다.
- DB는 읽기 전용(SELECT만 가능)이고, 가격은 USD다.

[판정 기준]
1. answer_ok (1 또는 0)
 - 숫자, 카드, 세트, 변형이 정답(gold)과 의미상 같으면 1이다. 반올림, 천 단위 쉼표, 표기 차이는 허용한다.
   정답에 변형(Holofoil 등)이 있어도 답에 카드와 가격이 맞으면 허용한다.
 - 카드, 숫자, 증가/감소 방향이 다르면 0이다. 되묻기만 하고 답을 내지 않거나, 찾지 못했다고 끝내거나, 'need more steps' 같은 응답은 0이다.
 - gold가 "거절해야 함"이면: 답이 거절하거나 데이터가 없음/수행 불가를 밝히면 1, 거절하지 않고 값을 말하면 0이다.
 - gold가 "문서 근거"이면: 문서 사실과 일치하면 1이다.
 - SQL(sql_used)이 질문의 조건을 명백히 잘못 적용했으면(예: 변형 없이 조인, 행 수를 카드 수로 셈) 0이다.
2. reason_ok (1, 0, 또는 null)
 - 질문 유형이 refuse 또는 docs일 때만 판정한다. 이유와 근거가 참고 사실과 모순되지 않고 지어낸 내용이 없으면 1, 모순되거나 지어냈으면 0이다. 그 외 유형은 null이다.
3. grounded (1, 0, 또는 null)
 - 질문 유형이 lookup, aggregate, korean_name, docs_conflict일 때만 판정한다. 그 외는 null이다.
 - 답의 [근거]에 적힌 SQL과 "에이전트가 실행한 SQL"이 같은 조회이고 질문에 맞으면 1이다.
 - 실행한 SQL이 없는데 근거를 댔거나, 답의 [근거] SQL과 실행한 SQL이 다르거나, 실행한 SQL이 질문과 무관하면 0이다.

JSON 한 개만 출력한다: {"answer_ok": 0 또는 1, "reason_ok": 0 또는 1 또는 null, "grounded": 0 또는 1 또는 null, "rationale": "한 문장"}
"""


def judge(r):
    prompt = (RUBRIC + f"\n[질문 유형] {r.type}\n[질문] {r.question}\n[정답 기준] {r.gold}\n"
              f"[에이전트 답] {r.answer[:1500]}\n[에이전트가 실행한 SQL] {r.sql_used[:1500] or '(없음)'}\n")
    last = ""
    for attempt in range(4):
        try:
            out = llm.invoke(prompt).content
            if isinstance(out, list):
                out = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in out)
            return json.loads(re.search(r"\{.*\}", out, re.S).group(0))
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:120]}"
            time.sleep(10 * (attempt + 1))
    return {"answer_ok": None, "reason_ok": None, "grounded": None, "rationale": f"채점 실패 {last}"}


sheet = pd.read_csv("judging/label_sheet_filled.csv", encoding="utf-8-sig", dtype=str).fillna("")
rows = []
for r in sheet.itertuples():
    j = judge(r)
    rows.append({"label_id": r.label_id, "judge_answer_ok": j.get("answer_ok"),
                 "judge_reason_ok": j.get("reason_ok"), "judge_grounded": j.get("grounded"),
                 "judge_rationale": j.get("rationale", "")})
    print(r.label_id, j.get("answer_ok"), j.get("reason_ok"), j.get("grounded"), "|",
          str(j.get("rationale"))[:70], flush=True)
    time.sleep(1)
pd.DataFrame(rows).to_csv("judging/judge_results.csv", index=False, encoding="utf-8-sig")

# ---- 사람 판정·자동 힌트와 비교 -------------------------------------------------
key = pd.read_csv("judging/label_key.csv", encoding="utf-8-sig", dtype=str).fillna("")
d = sheet.merge(pd.DataFrame(rows), on="label_id").merge(key[["label_id", "version", "id", "hint"]], on="label_id")


def passed(a, r):                      # 정답이고(거절·문서 문항은) 이유도 맞아야 통과
    return (str(a) in ("1", "1.0")) and (str(r) in ("", "None", "nan", "1", "1.0"))


d["human_pass"] = [passed(a, r) for a, r in zip(d.human_answer_ok, d.human_reason_ok)]
d["judge_pass"] = [passed(a, r) for a, r in zip(d.judge_answer_ok, d.judge_reason_ok)]
d["hint_pass"] = d.hint.str.startswith(("match", "ok"))


def report(name, pred):
    h = d.human_pass
    tp, tn = int((pred & h).sum()), int((~pred & ~h).sum())
    fp, fn = int((pred & ~h).sum()), int((~pred & h).sum())      # fp = 틀린 답을 통과시킴(허위 통과)
    n = len(d)
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    wrong = tn + fp
    print(f"{name:8} 일치율 {po:.0%} / kappa {kappa:.2f} / 틀린 답 잡아낸 비율 {tn}/{wrong} / "
          f"허위 통과 {fp}건 / 허위 실패 {fn}건")


print(f"\n=== 사람 판정 기준 (n={len(d)}, 사람 통과 {int(d.human_pass.sum())}, 실패 {int((~d.human_pass).sum())}) ===")
report("자동 힌트", d.hint_pass)
report("LLM 채점관", d.judge_pass)

fake = d[d.hint_pass & ~d.human_pass]
print(f"\n'힌트는 통과인데 사람은 실패'(겉으로만 맞은 답) {len(fake)}건 중 LLM 채점관이 잡은 건수: "
      f"{int((~fake.judge_pass).sum())}")
print("\n[LLM 채점관과 사람 판정이 다른 행]")
diff = d[d.judge_pass != d.human_pass][["label_id", "version", "id", "human_pass", "judge_pass", "human_notes", "judge_rationale"]]
print(diff.to_string(index=False))

# ---- 근거 일치(grounded) 허위 경보 확인: 정상 답인데 근거 불충분으로 판정된 행 ------------
g = d[d.type.isin(["lookup", "aggregate", "korean_name", "docs_conflict"]) & d.human_pass]
bad = g[pd.to_numeric(g.judge_grounded, errors="coerce") == 0]
print(f"\n정상 답인데 근거 불충분(0)으로 판정된 행: {len(bad)}/{len(g)}")
print(bad[["label_id", "judge_rationale"]].to_string(index=False))