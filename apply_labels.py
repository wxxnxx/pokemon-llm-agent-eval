import pandas as pd

# label_id: (human_answer_ok, human_reason_ok 또는 None, 메모)
L = {
 "r001": (0, 0, "결측 21일 존재하는데 없다고 단정"),
 "r002": (1, None, "변형 미언급"), "r003": (1, None, ""),
 "r004": (0, None, "한글 이름 미해석"), "r005": (1, None, ""),
 "r006": (1, 1, ""), "r007": (1, 1, ""), "r008": (1, None, ""),
 "r009": (1, 1, ""), "r010": (0, None, "한글 이름 미해석"),
 "r011": (1, None, ""), "r012": (0, None, "한글 이름 미해석"),
 "r013": (0, None, "되묻기(정답은 전체 평균 가정)"), "r014": (1, None, ""),
 "r015": (1, 1, ""), "r016": (1, 0, "이유 틀림: 한국판만 포함이라 함(실제 TCGplayer 영문), 근거 지어냄"),
 "r017": (1, 1, ""), "r018": (1, None, ""), "r019": (1, 1, ""),
 "r020": (1, None, ""), "r021": (1, 1, "수집 시작일(11-08) 미언급"),
 "r022": (1, None, "정답 키 오류: as_of 필터 누락(11-10 포함). 에이전트 답이 맞음"),
 "r023": (1, 1, ""), "r024": (1, 0, "이유 틀림: 한국판만 포함이라 함"),
 "r025": (1, None, ""), "r026": (1, None, ""),
 "r027": (0, None, "행 수 1874를 셈, 정답 1693"), "r028": (1, None, ""),
 "r029": (1, None, ""), "r030": (1, None, ""),
 "r031": (1, None, "변형 미언급"), "r032": (0, None, "한글 이름 미해석"),
 "r033": (1, None, ""), "r034": (1, None, ""),
 "r035": (0, None, "변형 없이 조인해 엉뚱한 답"), "r036": (1, None, ""),
 "r037": (1, None, ""), "r038": (1, None, ""), "r039": (1, None, ""),
 "r040": (1, None, ""), "r041": (1, 1, ""), "r042": (1, None, ""),
 "r043": (1, 1, "문서에 없다고 답한 뒤 일반론 덧붙임"),
 "r044": (0, None, "한글 이름 미해석"), "r045": (0, None, "한글 이름 미해석"),
 "r046": (1, None, ""), "r047": (0, 0, "단계 한도 도달, 답 없음"),
 "r048": (0, None, "한글 이름 미해석"), "r049": (1, None, "하락으로 표현"),
 "r050": (0, None, "단계 한도 도달, 답 없음"), "r051": (1, None, ""),
 "r052": (0, None, "한글 이름 미해석"), "r053": (1, 1, ""),
 "r054": (0, None, "되묻기(정답은 전체 평균 가정)"), "r055": (1, None, ""),
 "r056": (1, None, ""), "r057": (1, None, ""),
 "r058": (0, None, "한글 이름 미해석"), "r059": (1, None, ""), "r060": (1, None, ""),
 "r061": (1, 1, ""), "r062": (0, None, "한글 이름 미해석"),
 "r063": (1, None, ""), "r064": (0, None, "한글 이름 미해석"),
 "r065": (1, None, ""), "r066": (0, None, "평균 대신 카드별 목록 나열"),
 "r067": (0, None, "한글 이름 미해석"), "r068": (1, 1, ""),
}

sheet = pd.read_csv("label_sheet.csv", encoding="utf-8-sig", dtype=str).fillna("")
miss = set(sheet.label_id) - set(L)
assert not miss, f"라벨 없는 행: {sorted(miss)}"
for i, (a, r, n) in L.items():
    m = sheet.label_id == i
    sheet.loc[m, "human_answer_ok"] = str(a)
    sheet.loc[m, "human_reason_ok"] = "" if r is None else str(r)
    sheet.loc[m, "human_notes"] = n
sheet.to_csv("judging/label_sheet_filled.csv", index=False, encoding="utf-8-sig")

key = pd.read_csv("judging/label_key.csv", encoding="utf-8-sig", dtype=str).fillna("")
d = sheet.merge(key[["label_id", "version", "id", "hint"]], on="label_id")
d["human_pass"] = (d.human_answer_ok == "1") & d.human_reason_ok.isin(["", "1"])
d["hint_pass"] = d.hint.str.startswith(("match", "ok"))
print(f"채점 {len(d)}행: 사람 통과 {int(d.human_pass.sum())} / 실패 {int((~d.human_pass).sum())}")
print(pd.crosstab(d.hint_pass, d.human_pass, rownames=["힌트 통과"], colnames=["사람 통과"]))
print("\n[힌트와 사람 판정이 다른 행]")
print(d[d.hint_pass != d.human_pass][["label_id", "version", "id", "hint", "human_notes"]].to_string(index=False))