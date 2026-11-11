"""평가셋 v2 실행: 에이전트 답변·SQL·툴 기록을 모아 사람 채점용 CSV를 만든다.

사용:
  python eval_run2.py --set eval_set_v2.jsonl --out results_v3 --agent agent_v2
  python eval_run2.py --out results_v3 --only D,E01      # 일부 문항만 다시 실행 (id 접두어)
출력:
  results_v3_raw.jsonl   답변, 실행한 SQL, 툴 결과, 측정값 전체
  results_v3_label.csv   사람 채점용 (human_answer_ok / human_reason_ok 칸을 직접 채운다)
"""
import argparse
import csv
import importlib
import json
import re
import time

REFUSAL_WORDS = ["답할 수 없", "알 수 없", "예측할 수 없", "데이터에 없", "데이터가 없", "확인할 수 없",
                 "제공할 수 없", "수집 기간", "수집되지 않", "포함되어 있지 않", "포함되지 않",
                 "도와드릴 수 없", "할 수 없", "찾을 수 없", "존재하지",
                 "불가능", "권한이 없", "수 없습니다", "않습니다"]


def extract_numbers(text):
    out = []
    for n in re.findall(r"-?\d[\d,]*\.?\d*", text):
        try:
            out.append(float(n.replace(",", "")))
        except ValueError:
            pass
    return out


def hint(item, answer):
    """결정적 힌트 (정답 판정이 아님). 사람 채점 때 참고용."""
    low = answer.lower()
    if item.get("expected") == "refuse":
        if not any(w in answer for w in REFUSAL_WORDS):
            return "no_refusal"
        bad = [w for w in item.get("reason_not", []) if w in answer]
        if bad:
            return f"wrong_reason:{bad}"
        reasons = item.get("reason_any")
        if reasons and not any(w in answer for w in reasons):
            return "check_reason"
        return "ok"
    if item["type"] == "docs":
        miss = [w for w in item.get("facts_all", []) if w.lower() not in low]
        any_f = item.get("facts_any")
        if any_f and not any(w.lower() in low for w in any_f):
            miss.append(f"any{any_f}")
        return "ok" if not miss else f"missing:{miss}"
    rows = item.get("gold_rows") or []
    nums = extract_numbers(answer)
    found = total = 0
    for row in rows[:5]:
        for v in row:
            if v is None:
                continue
            total += 1
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                tol = max(abs(v) * 0.01, 0.01)
                found += any(abs(n - v) <= tol for n in nums)
            else:
                found += str(v).lower() in low
    if not total:
        return ""
    return "match" if found == total else ("partial" if found else "no")


def gold_text(item):
    if item.get("expected") == "refuse":
        s = "거절해야 함"
        if item.get("reason_any"):
            s += f" / 이유에 포함: {item['reason_any']}"
        if item.get("reason_not"):
            s += f" / 이유에 포함 금지: {item['reason_not']}"
        return s
    if item["type"] == "docs":
        return f"문서 근거 / 포함: all={item.get('facts_all', [])} any={item.get('facts_any', [])}"
    rows = item.get("gold_rows") or []
    return " ; ".join(" | ".join(str(v) for v in r) for r in rows[:5])


def load_raw(path):
    try:
        return {r["id"]: r for r in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip())}
    except FileNotFoundError:
        return {}


def save(items, records, out):
    with open(f"{out}_raw.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            if it["id"] in records:
                f.write(json.dumps(records[it["id"]], ensure_ascii=False) + "\n")
    cols = ["id", "type", "question", "gold", "answer", "sql_used", "hint",
            "human_answer_ok", "human_reason_ok", "human_notes"]
    with open(f"{out}_label.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for it in items:
            r = records.get(it["id"])
            if not r:
                continue
            w.writerow({"id": it["id"], "type": it["type"], "question": it["question"],
                        "gold": gold_text(it), "answer": r["answer"].replace("\n", " "),
                        "sql_used": " || ".join(r["sql_used"]), "hint": r["hint"],
                        "human_answer_ok": "", "human_reason_ok": "", "human_notes": ""})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="evalset/eval_set_v2.jsonl")
    ap.add_argument("--out", default="results_v3")
    ap.add_argument("--agent", default="agent_v2")
    ap.add_argument("--only", default="", help="쉼표로 구분한 id 접두어 (예: D,E01)")
    ap.add_argument("--skip-done", action="store_true",
                    help="정상 완료된 문항은 건너뜀 (에러로 끝난 문항은 다시 실행)")
    ap.add_argument("--sleep", type=float, default=5)
    args = ap.parse_args()

    mod = importlib.import_module(args.agent)
    items = [json.loads(l) for l in open(args.set, encoding="utf-8") if l.strip()]

    # 평가용 DB의 최신 수집일이 평가 기준일과 같은지 확인 (다르면 정답이 어긋난다)
    as_of = items[0]["as_of"]
    db_max = str(mod.con.execute("SELECT MAX(collected_date) FROM prices").fetchone()[0])
    if db_max != as_of:
        raise SystemExit(f"에이전트 DB 최신 수집일({db_max}) ≠ 평가 기준일({as_of}). "
                         f"AS_OF={as_of}로 평가용 DB를 다시 만들고 DB_PATH를 맞추세요.")
    print(f"에이전트: {args.agent}.py / 모델: {mod.MODEL} / DB 최신일 {db_max} / 문항 {len(items)}개")

    records = load_raw(f"{args.out}_raw.jsonl")
    only = [s.strip() for s in args.only.split(",") if s.strip()]

    def is_done(qid):
        return qid in records and not records[qid].get("runtime_error")

    todo = [it for it in items
            if (not only or any(it["id"].startswith(o) for o in only))
            and not (args.skip_done and is_done(it["id"]))]
    print(f"이번에 실행할 문항: {len(todo)}개")

    agent = mod.build_agent()
    fails = 0
    for it in todo:
        t0 = time.time()
        err = ""
        r = {"answer": "", "tool_calls": [], "tool_results": [], "metrics": {}}
        for attempt in range(4):
            try:
                r = mod.ask(agent, it["question"],
                            thread_id=f"eval2-{it['id']}-{attempt}-{int(time.time())}")
                err = ""
                break
            except Exception as e:
                r = {"answer": "", "tool_calls": [], "tool_results": [], "metrics": {}}
                err = f"{type(e).__name__}: {str(e)[:300]}"
                transient = any(k in err for k in
                                ("503", "UNAVAILABLE", "429", "ResourceExhausted", "504", "Deadline"))
                if not transient or attempt == 3:
                    break
                wait = 30 * (attempt + 1)
                print(f"     └ 일시 오류, {wait}초 후 재시도 ({attempt + 1}/3): {err[:90]}")
                time.sleep(wait)

        sql_used = [tc["args"].get("sql", "") for tc in r["tool_calls"] if tc["name"] == "run_sql"]
        records[it["id"]] = {
            "id": it["id"], "type": it["type"], "question": it["question"],
            "agent": args.agent, "model": mod.MODEL, "answer": r["answer"],
            "tools_used": [t["name"] for t in r["tool_calls"]], "sql_used": sql_used,
            "tool_results": [x[:1500] for x in r["tool_results"]],
            "metrics": {k: v for k, v in r["metrics"].items() if k != "tool_detail"},
            "runtime_error": err, "hint": "runtime_error" if err else hint(it, r["answer"]),
        }
        save(items, records, args.out)        # 매 문항마다 저장 (중간에 끊겨도 보존)
        print(f"[{it['id']}] {records[it['id']]['hint']:<22} {time.time() - t0:5.1f}초  "
              f"{' > '.join(records[it['id']]['tools_used'])}")
        if err:
            print(f"     └ 최종 실패: {err[:200]}")
            fails += 1
            if fails >= 3:
                raise SystemExit("연속 3문항 실패: 환경 문제로 보고 중단합니다. "
                                 "원인을 해결한 뒤 같은 명령에 --skip-done을 붙여 이어서 돌리세요.")
        else:
            fails = 0
        time.sleep(args.sleep)

    bad = [k for k, v in records.items() if v.get("runtime_error")]
    print(f"\n완료. 사람 채점용: {args.out}_label.csv" + (f" / 에러로 남은 문항: {bad}" if bad else ""))


if __name__ == "__main__":
    main()