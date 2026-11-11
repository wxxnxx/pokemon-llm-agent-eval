"""사람 채점 시트 생성: v3·v4·v5 결과를 섞어 힌트·버전을 숨긴 시트와 정답 키 파일을 만든다."""
import pandas as pd

RUNS = {"v3": "results/results_v3_v3_label.csv",
        "v4": "results/results_v3_v4_label.csv",
        "v5": "results/results_v3_v5_label.csv"}
PASS = ("match", "ok")
SAMPLE_FRAC = 0.4     # 힌트 통과 행 중 채점할 비율
SEED = 42

frames = []
for ver, path in RUNS.items():
    d = pd.read_csv(path, encoding="utf-8-sig")
    d = d[["id", "type", "question", "gold", "answer", "sql_used", "hint"]].copy()
    d.insert(0, "version", ver)
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
for c in ("answer", "sql_used", "hint", "gold"):
    df[c] = df[c].fillna("").astype(str)

is_pass = df["hint"].str.startswith(PASS)
sample = pd.concat([df[~is_pass], df[is_pass].sample(frac=SAMPLE_FRAC, random_state=SEED)])
sample = sample.sample(frac=1, random_state=7).reset_index(drop=True)   # 섞어서 버전·순서를 숨김
sample.insert(0, "label_id", [f"r{i + 1:03d}" for i in range(len(sample))])

sheet = sample[["label_id", "type", "question", "gold", "answer", "sql_used"]].copy()
sheet["human_answer_ok"] = ""
sheet["human_reason_ok"] = ""
sheet["human_notes"] = ""
sheet.to_csv("label_sheet.csv", index=False, encoding="utf-8-sig")
sample[["label_id", "version", "id", "type", "hint"]].to_csv("judging/label_key.csv", index=False, encoding="utf-8-sig")

print(f"채점할 행: {len(sheet)}개 (힌트 비통과 {int((~is_pass).sum())}개 전부 + 통과 {int(is_pass.sum() * SAMPLE_FRAC)}개 표본)")
print("→ label_sheet.csv 를 엑셀로 열어 human_* 칸을 채우세요. label_key.csv 는 보지 마세요.")