# scripts/p5_failure_analysis.py
"""
실패 분석: p3_2가 저장한 테스트 예측 결과(results/<EXP_NAME>_pred_test.csv)에서 틀린 것을 모아
"왜 틀렸는지"를 몸 각도로 확인한다.

몸 각도 (3D world 좌표, y가 위쪽):
- 몸통 기울기: 엉덩이 중심 → 어깨 중심 벡터가 위쪽(y)과 이루는 각도. 0도 = 서 있음, 90도 = 누움
- 허벅지 방향: 엉덩이 중심 → 무릎 중심 벡터가 위쪽과 이루는 각도. 180도 = 아래로 쭉 내림
- 무릎 각도: 엉덩이-무릎-발목 각도 (양쪽 평균). 180도 = 쭉 폄

결과:
- results/<EXP_NAME>_failures.csv          : 틀린 구간별 요약 (개수, 확신도, 몸 각도)
- results/<EXP_NAME>_angle_scatter.png     : 학습 데이터 각도 분포 위에 틀린 테스트 시퀀스 표시
- results/<EXP_NAME>_confidence.png        : 맞힌 것 / 틀린 것의 확신도(가장 큰 확률) 비교
- results/<EXP_NAME>_timeline_<구간>.png    : 가장 많이 틀린 구간의 시간에 따른 확률 변화
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import EXP_NAME

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
DATA_DIR = ROOT / "data" / "dataset"
RESULT_DIR = ROOT / "results"

SEQ_LENGTH = 30   # p2와 같게
CLASSES = ["kneeling", "prone", "sitting"]
COLORS = {"kneeling": "tab:blue", "prone": "tab:orange", "sitting": "tab:green"}


def angle_from_up(v):
    """벡터 v (N,3)가 위쪽(+y)과 이루는 각도 (도)"""
    cos = v[:, 1] / np.linalg.norm(v, axis=1)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def joint_angle(a, b, c):
    """b에서 a, c로 가는 두 벡터 사이 각도 (도)"""
    u, v = a - b, c - b
    cos = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def body_angles(motion):
    """motion: (T,33,3) → 시퀀스 평균 [몸통 기울기, 허벅지 방향, 무릎 각도]"""
    hip = (motion[:, 23] + motion[:, 24]) / 2
    shoulder = (motion[:, 11] + motion[:, 12]) / 2
    knee = (motion[:, 25] + motion[:, 26]) / 2
    torso = angle_from_up(shoulder - hip)
    thigh = angle_from_up(knee - hip)
    knee_angle = (joint_angle(motion[:, 23], motion[:, 25], motion[:, 27]) +
                  joint_angle(motion[:, 24], motion[:, 26], motion[:, 28])) / 2
    return torso.mean(), thigh.mean(), knee_angle.mean()


def add_angles(df, split):
    """df의 각 시퀀스(file, start_frame)에 몸 각도 3개를 붙인다"""
    cache = {}
    rows = []
    for _, r in df.iterrows():
        if r["file"] not in cache:
            path = list((PROCESSED_DIR / split).glob(f"*/{r['file']}"))[0]
            cache[r["file"]] = np.load(path)
        motion = cache[r["file"]][r["start_frame"]:r["start_frame"] + SEQ_LENGTH]
        rows.append(body_angles(motion))
    df[["torso", "thigh", "knee"]] = np.array(rows)
    return df


def main():
    # 1) 테스트 예측 결과 + 몸 각도
    test = pd.read_csv(RESULT_DIR / f"{EXP_NAME}_pred_test.csv")
    test = add_angles(test, "test")
    test["segment"] = test["file"].str.replace(r"_p\d+_raw\.npy$", "", regex=True)
    test["correct"] = test["true"] == test["pred"]
    test["confidence"] = test[[f"prob_{c}" for c in CLASSES]].max(axis=1)

    # 2) 비교용: 학습 데이터 각도 분포 (p2가 저장한 meta.json, 증강 복사본은 중복이라 제외)
    with open(DATA_DIR / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    train = pd.DataFrame(meta["train"], columns=["file", "start_frame"]).drop_duplicates()
    train["true"] = [list((PROCESSED_DIR / "train").glob(f"*/{f}"))[0].parent.name for f in train["file"]]
    train = add_angles(train, "train")

    print("학습 데이터 클래스별 몸 각도 (중앙값)")
    print(train.groupby("true")[["torso", "thigh", "knee"]].median().round(0))

    # 3) 틀린 구간 요약
    wrong = test[~test["correct"]]
    print(f"\n테스트 {len(test)}개 중 틀린 것: {len(wrong)}개")

    summary = []
    for seg, g in test.groupby("segment"):
        w = g[~g["correct"]]
        if len(w) == 0:
            continue
        summary.append({
            "segment": seg,
            "true": g["true"].iloc[0],
            "pred": w["pred"].value_counts().to_dict(),
            "n_wrong": len(w),
            "n_total": len(g),
            "conf_wrong": round(w["confidence"].mean(), 3),
            "torso": round(w["torso"].mean()),
            "thigh": round(w["thigh"].mean()),
            "knee": round(w["knee"].mean()),
        })
    summary = pd.DataFrame(summary).sort_values("n_wrong", ascending=False)
    summary.to_csv(RESULT_DIR / f"{EXP_NAME}_failures.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))

    # 4) 각도 산점도: 학습 분포(점) 위에 틀린 테스트(X)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (xcol, ycol) in zip(axes, [("torso", "knee"), ("torso", "thigh")]):
        for c in CLASSES:
            t = train[train["true"] == c]
            ax.scatter(t[xcol], t[ycol], s=6, alpha=0.25, color=COLORS[c], label=f"train {c}")
        for c in CLASSES:
            w = wrong[wrong["true"] == c]
            ax.scatter(w[xcol], w[ycol], s=60, marker="x", color=COLORS[c], linewidths=2,
                       label=f"test wrong (true={c})" if len(w) else None)
        for seg, g in wrong.groupby("segment"):
            ax.annotate(seg[:4], (g[xcol].mean(), g[ycol].mean()), fontsize=8,
                        xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel({"torso": "torso tilt (deg, 0=upright, 90=lying)"}[xcol])
        ax.set_ylabel({"knee": "knee angle (deg, 180=straight)",
                       "thigh": "thigh direction (deg, 180=pointing down)"}[ycol])
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"{EXP_NAME}: test failures on top of train angle distribution")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / f"{EXP_NAME}_angle_scatter.png", dpi=150)
    plt.close()

    # 5) 확신도: 틀린 것은 덜 확신하는가?
    plt.figure(figsize=(6, 4))
    bins = np.linspace(0.33, 1, 21)
    plt.hist(test[test["correct"]]["confidence"], bins=bins, alpha=0.6, density=True, label="correct")
    plt.hist(wrong["confidence"], bins=bins, alpha=0.6, density=True, label="wrong")
    plt.xlabel("confidence (max probability)")
    plt.ylabel("density")
    plt.title(f"{EXP_NAME}: confidence of correct vs wrong")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULT_DIR / f"{EXP_NAME}_confidence.png", dpi=150)
    plt.close()
    print(f"\n확신도 평균: 맞힌 것 {test[test['correct']]['confidence'].mean():.3f}"
          f" / 틀린 것 {wrong['confidence'].mean():.3f}")

    # 6) 가장 많이 틀린 구간: 시간에 따른 클래스 확률
    seg = summary["segment"].iloc[0]
    g = test[test["segment"] == seg].sort_values(["file", "start_frame"]).reset_index(drop=True)
    plt.figure(figsize=(9, 3.5))
    for c in CLASSES:
        plt.plot(g.index, g[f"prob_{c}"], marker="o", ms=3, color=COLORS[c], label=c)
    plt.xlabel("sequence index (time order, 15 frames apart)")
    plt.ylabel("probability")
    plt.title(f"{seg} (true = {g['true'].iloc[0]})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULT_DIR / f"{EXP_NAME}_timeline_{seg}.png", dpi=150)
    plt.close()

    print(f"\n그림 저장 → results/{EXP_NAME}_angle_scatter.png, _confidence.png, _timeline_{seg}.png")


if __name__ == "__main__":
    main()
