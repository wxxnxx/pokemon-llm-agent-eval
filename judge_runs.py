"""전 버전(v2~v6)을 채점관으로 채점해 버전별 통과율(95% 신뢰구간)을 낸다."""
import json
import math
import os
import re
import time

import pandas as pd
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from eval_run2 import gold_text

load_dotenv(".env", encoding="utf-8-sig", override=True)
llm = init_chat_model(os.getenv("JUDGE_MODEL", "google_genai:gemini-3.8-flash"),
                      temperature=0, max_retries=2, timeout=90)
RUBRIC = re.search(r'RUBRIC = """(.*?)"""', open("judge.py", encoding="utf-8").read(), re.S).group(1)

RUNS = {"v2": "results/results_v3_v2_raw.jsonl", "v3": "results/results_v3_v3_raw.jsonl", "v4": "results/results_v3_v4_raw.jsonl",
        "v5": "results/results_v3_v5_raw.jsonl", "v6": "results/results_v3_v6_raw.jsonl"}
HOLD = {"v5": "results/holdout_v5_raw.jsonl", "v6": "results/holdout_v6_raw.jsonl"}
CACHE = "judge_runs_cache.jsonl"

items = {r["id"]: r for r in (json.loads(l) for l in open("evalset/eval_set_v2.jsonl", encoding="utf-8") if l.strip())}
cache = {}
if os.path.exists(CACHE):
    cache = {r["key"]: r for r in (json.loads(l) for l in open(CACHE, encoding="utf-8") if l.strip())}


def load(path):
    return {r["id"]: r for r in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip())}


def judge(item, rec):
    prompt = (RUBRIC + f"\n[질문 유형] {item['type']}\n[질문] {item['question']}\n[정답 기준] {gold_text(item)}\n"
              f"[에이전트 답] {rec['answer'][:1500]}\n[에이전트가 실행한 SQL] {' || '.join(rec['sql_used'])[:1500] or '(없음)'}\n")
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
    return str(j.get("answer_ok")) in ("1", "1.0") and str(j.get("reason_ok")) in ("None", "nan", "1", "1.0")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d, (c + m) / d


def score(runs, pick):
    out = []
    for ver, path in runs.items():
        for qid, rec in load(path).items():
            if qid not in items or not pick(qid):
                continue
            key = f"{ver}:{qid}:{path}"
            if key not in cache:
                j = judge(items[qid], rec)
                cache[key] = {"key": key, **j}
                with open(CACHE, "a", encoding="utf-8") as f:
                    f.write(json.dumps(cache[key], ensure_ascii=False) + "\n")
                print(key, j.get("answer_ok"), j.get("reason_ok"), j.get("grounded"), flush=True)
                time.sleep(1)
            j = cache[key]
            out.append({"version": ver, "id": qid, "type": items[qid]["type"], "pass": passed(j),
                        "ungrounded": str(j.get("grounded")) in ("0", "0.0")})
    return pd.DataFrame(out)


def table(df, title):
    print(f"\n=== {title} ===")
    for ver, g in df.groupby("version"):
        k, n = int(g["pass"].sum()), len(g)
        lo, hi = wilson(k, n)
        print(f"{ver}: {k}/{n} = {k / n:.0%}  (95% 신뢰구간 {lo:.0%}~{hi:.0%}) / 근거 불충분 {int(g.ungrounded.sum())}건")
    print(df.pivot_table(index="type", columns="version", values="pass", aggfunc="sum").fillna(0).astype(int).to_string())
    print("문항 수:", df.groupby("type").id.nunique().to_dict())


main_df = score(RUNS, lambda q: not q.startswith("C1"))        # 기존 41문항
table(main_df, "기존 41문항 버전별 통과율 (채점관 기준)")
hold_df = score(HOLD, lambda q: q.startswith("C1"))            # 보류 6문항
table(hold_df, "보류 문항(C10~C15) 통과율")
main_df.to_csv("judging/judge_runs_main.csv", index=False, encoding="utf-8-sig")