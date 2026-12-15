
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 36, num_classes=2):
        super().__init__()

        # 양쪽 어깨, 팔꿈치, 손목
        self.joints = [11, 12, 13, 14, 15, 16]

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        # 기존 입력: (영상 구간 수, 30, 99)
        points = x.reshape(x.shape[0], x.shape[1], 33, 3)

        left_shoulder = points[:, :, 11, :]
        right_shoulder = points[:, :, 12, :]

        # 어깨 중심과 평균 어깨너비
        center = (left_shoulder + right_shoulder) / 2

        width = torch.linalg.vector_norm(
            left_shoulder - right_shoulder,
            dim=-1,
        )
        scale = width.mean(dim=1).clamp_min(1e-4)
        scale = scale[:, None, None, None]

        # 실험 10과 동일한 상체 상대 좌표
        upper_body = points[:, :, self.joints, :]
        positions = (
            upper_body - center.unsqueeze(2)
        ) / scale

        # 이전 프레임 대비 이동량
        # 첫 프레임은 이전 프레임이 없으므로 0
        displacement = torch.zeros_like(positions)
        displacement[:, 1:] = (
            positions[:, 1:] - positions[:, :-1]
        )

        # 관절당 위치 3개 + 이동량 3개
        features = torch.cat(
            [positions, displacement],
            dim=-1,
        )

        return self.network(features)

def main():
    torch.manual_seed(42)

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

    # Create MLP model
    model = ActionMLP(num_classes=3).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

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

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)


        # 악기별 정답 비율을 동일한 비중으로 평균
        class_correct = np.zeros(3, dtype=np.int64)
        class_total = np.zeros(3, dtype=np.int64)

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                predictions = model(X).argmax(dim=1)

                for class_id in range(3):
                    mask = y == class_id
                    class_total[class_id] += mask.sum().item()
                    class_correct[class_id] += (
                        (predictions == y) & mask
                    ).sum().item()

        if np.any(class_total == 0):
            raise ValueError("검증 데이터에 없는 클래스가 있습니다.")

        class_recalls = class_correct / class_total
        balanced_acc = class_recalls.mean()

        print(
            f"악기별 정답 비율: {np.round(class_recalls, 3)} | "
            f"평균: {balanced_acc:.3f}"
        )


        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if balanced_acc > best_val_acc:
            best_val_acc = balanced_acc

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_mlp.pth"
            )

    print("\nTraining completed.")
    print(f"Best balanced validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()
