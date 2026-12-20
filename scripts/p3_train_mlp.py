
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import EXP_NAME, DROPOUT, WEIGHT_DECAY, MODEL_TYPE, SEED

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / f"best_{EXP_NAME}.pth"   # 실험마다 따로 저장

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2, dropout=DROPOUT):
        super().__init__()

        # 실험 3: dropout > 0 이면 은닉층 뒤에 Dropout을 넣는다
        # (0이면 원래 베이스라인 구조와 똑같아서 이전 실험 체크포인트도 그대로 읽힌다)
        layers = [nn.Flatten(), nn.Linear(input_size, 128), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [nn.Linear(128, 64), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(64, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# 1D CNN: 99개 좌표를 "채널", 30프레임을 "시간"으로 보고 시간축을 따라 필터를 민다
# 커널 5 = 약 0.17초 구간을 한 번에 봄. 마지막에 시간축 평균을 내서
# 자세가 창 안 어디에 있든 같은 특징이 나오게 함
class ActionCNN(nn.Module):
    def __init__(self, num_features=99, num_classes=2, dropout=DROPOUT):
        super().__init__()

        layers = [nn.Conv1d(num_features, 64, kernel_size=5, padding=2), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [nn.Conv1d(64, 64, kernel_size=5, padding=2), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, num_classes)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # 입력 (배치, 30, 99) → Conv1d가 원하는 (배치, 99, 30)으로 바꿈
        return self.network(x.permute(0, 2, 1))


def make_model(num_classes):
    # config.py 의 MODEL_TYPE 에 따라 모델을 만든다 (p3, p3_2, p4가 같이 씀)
    if MODEL_TYPE == "cnn":
        return ActionCNN(num_classes=num_classes)
    return ActionMLP(num_classes=num_classes)


def main():
    torch.manual_seed(SEED)   # 시드는 config.py 에서 (42, 43, 44)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # 클래스 수는 p2가 만든 labels.json 기준 (원본은 3으로 직접 적혀 있었음)
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    num_classes = len(labels)

    # Create model (MLP 또는 CNN)
    model = make_model(num_classes).to(device)
    print("Model:", MODEL_TYPE, "| parameters:", sum(p.numel() for p in model.parameters()))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY   # 실험 3: 가중치가 너무 커지지 않게 (0이면 원래와 같음)
    )

    # 최고 모델 선택 기준: 전체 정확도 대신 "클래스별 정확도의 평균"
    # (val 시퀀스 수가 클래스마다 달라서, 많은 클래스 하나가 점수를 좌우하지 않게)
    best_val_bal_acc = -1.0
    history = []   # 학습 곡선용

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        class_correct = [0] * num_classes
        class_total = [0] * num_classes

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

                pred = logits.argmax(dim=1)
                for c in range(num_classes):
                    class_correct[c] += ((pred == c) & (y == c)).sum().item()
                    class_total[c] += (y == c).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)
        class_acc = [class_correct[c] / class_total[c] for c in range(num_classes)]
        val_bal_acc = sum(class_acc) / num_classes

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f} | "
            f"Val Bal Acc: {val_bal_acc:.3f}"
        )

        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = val_bal_acc

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

        history.append([epoch + 1, train_loss, train_acc, val_loss, val_acc, val_bal_acc])

    print("\nTraining completed.")
    print(f"Best validation balanced accuracy: {best_val_bal_acc:.3f}")
    print(f"Saved model → {MODEL_PATH.relative_to(ROOT)}")

    # 학습 곡선 저장 (train과 val의 차이가 크면 과적합)
    history = np.array(history)
    np.savetxt(RESULT_DIR / f"{EXP_NAME}_history.csv", history, delimiter=",", fmt="%.4f",
               header="epoch,train_loss,train_acc,val_loss,val_acc,val_bal_acc", comments="")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history[:, 0], history[:, 1], label="train")
    axes[0].plot(history[:, 0], history[:, 3], label="val")
    axes[0].set_title(f"{EXP_NAME} - loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(history[:, 0], history[:, 2], label="train acc")
    axes[1].plot(history[:, 0], history[:, 4], label="val acc")
    axes[1].plot(history[:, 0], history[:, 5], label="val balanced acc")
    axes[1].set_title(f"{EXP_NAME} - accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(RESULT_DIR / f"{EXP_NAME}_learning_curve.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
