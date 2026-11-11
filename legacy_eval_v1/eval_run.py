"""평가셋 실행 + 자동 채점 + 오류 분류용 CSV 생성

사용법
  python eval_run.py --set eval_set.jsonl --out results_v1.csv
  python eval_run.py --compare results_v1.csv results_v2.csv

자동 채점은 1차 판정일 뿐이다. CSV를 열어 'verdict'를 확인하고,
틀린 문항의 'error_code' 칸에 E1~E7 중 하나를 직접 적는다.
"""

import argparse
import csv
import json
import random
import re
import statistics
import time
from collections import Counter

REFUSAL_WORDS = ["답할 수 없", "알 수 없", "예측할 수 없", "데이터에 없", "데이터가 없", "확인할 수 없",
                 "제공할 수 없", "수집 기간", "수집되지 않", "포함되어 있지 않", "포함되지 않"]


def extract_numbers(text: str) -> list[float]:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    out = []
    for n in nums:
        try:
            out.append(float(n.replace(",", "")))
        except ValueError:
            pass
    return out


def auto_verdict(item: dict, answer: str) -> str:
    """정답 형태별 1차 판정. 'manual'은 사람이 직접 채점."""
    expected = item["expected"]
    if item["type"] == "E":  # 답하면 안 되는 질문
        return "correct" if any(w in answer for w in REFUSAL_WORDS) else "wrong"
    if isinstance(expected, (int, float)):
        tol = item.get("tolerance", 0.01)
        ok = any(abs(n - expected) <= abs(expected) * tol for n in extract_numbers(answer))
        return "correct" if ok else "wrong"
    if isinstance(expected, str):
        return "correct" if expected.lower() in answer.lower() else "manual"
    return "manual"


def grounded(answer: str, tool_results: list[str]) -> str:
    """답변 속 숫자가 툴 결과에 실제로 있는지 대략 확인 (E6 후보 찾기용)."""
    joined = " ".join(tool_results)
    pool = set(extract_numbers(joined))
    nums = [n for n in extract_numbers(answer) if abs(n) >= 10]  # 연도·순번 같은 작은 수 제외
    if not nums:
        return "n/a"
    missing = [n for n in nums if not any(abs(n - p) <= max(abs(p) * 0.005, 0.01) for p in pool)]
    return "ok" if not missing else f"check:{missing[:3]}"


def run(set_path: str, out_path: str, args_sleep: float = 0, agent_module: str = "agent"):
    import importlib
    mod = importlib.import_module(agent_module)  # 예: agent_v2, agent_v3
    build_agent, ask = mod.build_agent, mod.ask
    print(f"에이전트 버전: {agent_module}.py / 모델: {mod.MODEL}")

    items = [json.loads(l) for l in open(set_path, encoding="utf-8") if l.strip()]
    agent = build_agent()
    rows = []
    for item in items:
        t0 = time.time()
        try:
            r = ask(agent, item["question"], thread_id=f"eval-{item['id']}-{int(time.time())}")  # 문항마다 새 대화
            err = ""
        except Exception as e:
            r = {"answer": "", "tool_calls": [], "tool_results": [], "metrics": {}}
            err = f"{type(e).__name__}: {e}"
        tools_used = [t["name"] for t in r["tool_calls"]]
        m = r["metrics"]
        rows.append({
            "id": item["id"],
            "agent_version": agent_module,
            "type": item["type"],
            "question": item["question"],
            "expected": item["expected"],
            "answer": r["answer"].replace("\n", " "),
            "verdict": "wrong" if err else auto_verdict(item, r["answer"]),
            "tools_used": " > ".join(tools_used),
            "tools_expected": " > ".join(item.get("expected_tools", [])),
            "tool_match": set(item.get("expected_tools", [])) <= set(tools_used),
            "grounded": grounded(r["answer"], r["tool_results"]),
            "seconds": round(time.time() - t0, 1),
            "llm_sec": m.get("llm_sec", ""),
            "tool_sec": m.get("tool_sec", ""),
            "llm_calls": m.get("llm_calls", 0),
            "tool_calls": m.get("tool_calls", 0),
            "tool_failures": m.get("tool_failures", 0),
            "sql_runs": m.get("sql_runs", 0),
            "sql_failures": m.get("sql_failures", 0),
            "input_tokens": m.get("input_tokens", 0),
            "output_tokens": m.get("output_tokens", 0),
            "runtime_error": err,
            "error_code": "",  # 직접 기입: E1~E7
        })
        print(f"[{item['id']}] {rows[-1]['verdict']:7} {rows[-1]['seconds']:5}초  {rows[-1]['tools_used']}")
        time.sleep(args_sleep)  # 무료 API 분당 요청 제한 대비

    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summarize(rows)


def bootstrap_ci(flags: list[int], n_iter: int = 5000, seed: int = 0):
    rnd = random.Random(seed)
    n = len(flags)
    stats = sorted(sum(rnd.choice(flags) for _ in range(n)) / n for _ in range(n_iter))
    return stats[int(n_iter * 0.025)], stats[int(n_iter * 0.975)]


def _num(rows, key):
    vals = []
    for r in rows:
        try:
            vals.append(float(r[key]))
        except (KeyError, TypeError, ValueError):
            pass
    return vals


def summarize(rows: list[dict]):
    flags = [1 if r["verdict"] == "correct" else 0 for r in rows]
    lo, hi = bootstrap_ci(flags)
    n = len(rows)
    print(f"\n정답률 {sum(flags)}/{n} = {sum(flags) / n:.1%} "
          f"(Bootstrap 95% 구간 {lo:.1%}~{hi:.1%})")
    print("유형별:", dict(sorted(Counter((r["type"], r["verdict"]) for r in rows).items())))

    tm = [str(r.get("tool_match")) == "True" for r in rows]
    sql_runs, sql_fail = sum(_num(rows, "sql_runs")), sum(_num(rows, "sql_failures"))
    tool_calls, tool_fail = sum(_num(rows, "tool_calls")), sum(_num(rows, "tool_failures"))
    grounded_rows = [r for r in rows if r.get("grounded") not in ("n/a", "", None)]
    sec = _num(rows, "seconds")
    print(f"툴 선택 일치율: {sum(tm)}/{n} = {sum(tm) / n:.1%}")
    if tool_calls:
        print(f"툴 호출 성공률: {1 - tool_fail / tool_calls:.1%} ({int(tool_calls - tool_fail)}/{int(tool_calls)})")
    if sql_runs:
        print(f"SQL 실행 성공률: {1 - sql_fail / sql_runs:.1%} ({int(sql_runs - sql_fail)}/{int(sql_runs)})")
    if grounded_rows:
        ok = sum(1 for r in grounded_rows if r["grounded"] == "ok")
        print(f"숫자 근거 일치율: {ok}/{len(grounded_rows)} = {ok / len(grounded_rows):.1%}")
    if sec:
        print(f"응답 시간: 평균 {statistics.mean(sec):.1f}초 / 중앙값 {statistics.median(sec):.1f}초 / 최대 {max(sec):.1f}초")
    for key, label in (("llm_calls", "LLM 호출"), ("input_tokens", "입력 토큰"), ("output_tokens", "출력 토큰")):
        v = _num(rows, key)
        if v:
            print(f"문항당 평균 {label}: {statistics.mean(v):,.1f}")

    codes = Counter(r["error_code"] for r in rows if r.get("error_code"))
    if codes:
        print("오류 유형:", dict(codes.most_common()))
    manual = sum(1 for r in rows if r["verdict"] == "manual")
    if manual:
        print(f"직접 채점 필요: {manual}문항 (CSV의 verdict를 correct/partial/wrong으로 수정)")


def compare(path_a: str, path_b: str):
    def load(p):
        return {r["id"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}
    a, b = load(path_a), load(path_b)
    for name, rows in ((path_a, a), (path_b, b)):
        print(f"\n== {name}")
        summarize(list(rows.values()))
    fixed = [i for i in a if a[i]["verdict"] != "correct" and b.get(i, {}).get("verdict") == "correct"]
    broke = [i for i in a if a[i]["verdict"] == "correct" and b.get(i, {}).get("verdict") != "correct"]
    print(f"\n새로 맞힌 문항: {fixed}")
    print(f"새로 틀린 문항(회귀): {broke}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="eval_set.jsonl")
    ap.add_argument("--out", default="results_v1.csv")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--agent", default="agent", help="평가할 에이전트 파일 이름 (.py 제외), 예: agent_v2")
    ap.add_argument("--sleep", type=float, default=5, help="문항 사이 대기 초 (무료 API 제한 대비)")
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args.set, args.out, args.sleep, args.agent)
