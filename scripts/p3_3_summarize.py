# p3_3: experiments.csv (시드별 한 줄) → 실험별 평균 ± 표준편차 (results/experiments_summary.csv)
from pathlib import Path
import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results"
df = pd.read_csv(RES / "experiments.csv")
df["exp_base"] = df["exp"].str.replace(r"_s\d+$", "", regex=True)
order = list(dict.fromkeys(df["exp_base"]))
cols = [c for c in df.columns if c.endswith("bal_acc") or "recall" in c]
rows = []
for e in order:
    d = df[df["exp_base"] == e]
    row = {"exp": e, "n_seed": len(d)}
    for c in cols:
        if d[c].notna().any():
            row[c + "_mean"] = round(d[c].mean(), 4)
            row[c + "_std"] = round(d[c].std(ddof=0), 4)
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(RES / "experiments_summary.csv", index=False, encoding="utf-8-sig")
show = ["exp", "val_bal_acc_mean", "val_bal_acc_std"] + [c for c in out.columns if c.startswith("test_bal_acc")]
print(out[show].to_string(index=False))
