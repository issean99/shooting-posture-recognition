# p5_3: 테스트를 본 실험(최종 4a, 확인 5)의 점수를 "전체" / "정뒤 구간 제외" / 직접 촬영으로 나눠서 표로 저장
import os
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
EXPS = [f"{e}_s{s}" for e in ["exp4a_rot15", "exp5_backview"] for s in [42, 43, 44]]
BACK_SEGMENTS = ["matut4eb1eE_583-684s", "0jizE1tQfuw_6-10s"]   # 정뒤(back) 테스트 구간
OWN_VIDEOS = ["own01", "own02"]                                  # 직접 촬영

rows = []
for exp in EXPS:
    df = pd.read_csv(os.path.join(RESULTS, f"{exp}_pred_test.csv"))
    is_back = df["file"].str.startswith(tuple(BACK_SEGMENTS))
    is_own = df["file"].str.startswith(tuple(OWN_VIDEOS))
    back_prone = df[is_back & (df["true"] == "prone")]
    own = df[is_own]
    rows.append({
        "exp": exp,
        "test_bal_acc_all": round(balanced_accuracy_score(df["true"], df["pred"]), 4),
        "test_bal_acc_without_back": round(balanced_accuracy_score(df[~is_back]["true"], df[~is_back]["pred"]), 4),
        "back_prone_correct": int((back_prone["pred"] == "prone").sum()),
        "back_prone_total": len(back_prone),
        "own_bal_acc": round(balanced_accuracy_score(own["true"], own["pred"]), 4),
        "own_correct": int((own["true"] == own["pred"]).sum()),
        "own_total": len(own),
        "own_kneel_correct": int(((own["true"] == "kneeling") & (own["pred"] == "kneeling")).sum()),
        "own_kneel_total": int((own["true"] == "kneeling").sum()),
    })

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RESULTS, "test_back_view_split.csv"), index=False)
print(out.to_string(index=False))
