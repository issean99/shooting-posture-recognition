# scripts/p3_2_evaluate.py
"""
p3에서 저장한 best 모델을 val / test 세트로 평가한다. (원본에는 테스트 평가가 없어서 추가)
- 정확도, 클래스별 정확도 평균(balanced accuracy), precision / recall / F1
- 혼동 행렬(confusion matrix) 그림
- 시퀀스별 예측 결과 CSV (어느 파일의 몇 번째 프레임인지 포함 → 실패 분석용)

결과는 results/<EXP_NAME>_... 로 저장된다.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import make_model
from config import EXP_NAME, EVAL_TEST

DATA_DIR = ROOT / "data" / "dataset"
MODEL_PATH = ROOT / "checkpoints" / f"best_{EXP_NAME}.pth"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
# EXP_NAME 은 config.py 에서 설정 (실험마다 결과가 따로 저장됨)


def evaluate(split, model, class_names):
    X = np.load(DATA_DIR / f"X_{split}.npy")
    y = np.load(DATA_DIR / f"y_{split}.npy")

    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
        prob = torch.softmax(logits, dim=1).numpy()
    pred = prob.argmax(axis=1)

    acc = accuracy_score(y, pred)
    bal_acc = balanced_accuracy_score(y, pred)
    report = classification_report(y, pred, labels=range(len(class_names)),
                                   target_names=class_names, digits=3, zero_division=0)
    print(f"\n===== {split} =====")
    print(f"Accuracy: {acc:.3f} | Balanced Accuracy: {bal_acc:.3f}")
    print(report)

    # 혼동 행렬: 왼쪽은 개수, 오른쪽은 행(정답) 기준 비율
    cm = confusion_matrix(y, pred, labels=range(len(class_names)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title(f"{EXP_NAME} / {split} (count)")
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    ConfusionMatrixDisplay(cm_norm, display_labels=class_names).plot(ax=axes[1], cmap="Blues",
                                                                     colorbar=False, values_format=".2f")
    axes[1].set_title(f"{EXP_NAME} / {split} (row-normalized)")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / f"{EXP_NAME}_cm_{split}.png", dpi=150)
    plt.close()

    # 시퀀스별 예측 결과 저장
    with open(DATA_DIR / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)[split]
    df = pd.DataFrame(meta, columns=["file", "start_frame"])
    df["video_id"] = df["file"].str[:11]
    df["true"] = [class_names[i] for i in y]
    df["pred"] = [class_names[i] for i in pred]
    for i, c in enumerate(class_names):
        df[f"prob_{c}"] = prob[:, i].round(3)
    df.to_csv(RESULT_DIR / f"{EXP_NAME}_pred_{split}.csv", index=False, encoding="utf-8-sig")

    # 영상별 정확도: 테스트 시퀀스가 한 영상(HtYz)에 몰려 있어서 전체 정확도만 보면 착시가 생김
    df["correct"] = df["true"] == df["pred"]
    per_video = df.groupby(["true", "video_id"])["correct"].agg(["count", "mean"]).reset_index()
    per_video.columns = ["class", "video_id", "n_seq", "accuracy"]
    per_video.to_csv(RESULT_DIR / f"{EXP_NAME}_per_video_{split}.csv", index=False, encoding="utf-8-sig")
    print(per_video.to_string(index=False))
    video_mean_acc = per_video["accuracy"].mean()
    print(f"Mean of per-video accuracy: {video_mean_acc:.3f}")

    return {"accuracy": round(acc, 4), "balanced_accuracy": round(bal_acc, 4),
            "per_video_mean_accuracy": round(video_mean_acc, 4),
            "report": classification_report(y, pred, labels=range(len(class_names)),
                                             target_names=class_names, output_dict=True,
                                             zero_division=0),
            "confusion_matrix": cm.tolist()}


def main():
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [name for name, _ in sorted(labels.items(), key=lambda x: x[1])]

    model = make_model(len(class_names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    # 테스트는 최종 모델을 고른 뒤에만 본다 (config.py 의 EVAL_TEST)
    splits = ["val", "test"] if EVAL_TEST else ["val"]
    results = {split: evaluate(split, model, class_names) for split in splits}

    with open(RESULT_DIR / f"{EXP_NAME}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved → results/{EXP_NAME}_*")

    # 실험 비교표에 한 줄 추가 (같은 이름이 있으면 덮어씀)
    row = {"exp": EXP_NAME}
    for split in splits:
        row[f"{split}_acc"] = results[split]["accuracy"]
        row[f"{split}_bal_acc"] = results[split]["balanced_accuracy"]
        row[f"{split}_video_acc"] = results[split]["per_video_mean_accuracy"]
        for c in class_names:
            row[f"{split}_recall_{c}"] = round(results[split]["report"][c]["recall"], 4)
    table_path = RESULT_DIR / "experiments.csv"
    table = pd.read_csv(table_path) if table_path.exists() else pd.DataFrame()
    if len(table):
        table = table[table["exp"] != EXP_NAME]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.to_csv(table_path, index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
