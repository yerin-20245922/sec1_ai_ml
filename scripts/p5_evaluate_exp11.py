from pathlib import Path
import json

import numpy as np
import torch
import matplotlib.pyplot as plt

from p3_train_mlp_exp11 import ActionMLP

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset_exp11"
OUT_DIR = ROOT / "results" / "final_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # 검증 데이터와 클래스 이름
    X = np.load(DATA_DIR / "X_val.npy")
    y_true = np.load(DATA_DIR / "y_val.npy")

    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)

    class_names = sorted(labels, key=labels.get)
    n_classes = len(class_names)


    y_train = np.load(DATA_DIR / "y_train.npy")

    print("\n악기별 동작 구간 수")
    for name in class_names:
        label = labels[name]
        print(
            f"{name}: "
            f"학습 {int((y_train == label).sum())}개 / "
            f"검증 {int((y_true == label).sum())}개"
    )



    # 보관해둔 기본 모델 불러오기
    model = ActionMLP(num_classes=n_classes)
    model.load_state_dict(
        torch.load(
            ROOT / "checkpoints" / "exp11_mlp.pth",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.eval()

    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
        y_pred = logits.argmax(dim=1).numpy()

    # 행: 실제 정답 / 열: 예측
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)

    accuracy = (y_true == y_pred).mean()
    print(f"Validation accuracy: {accuracy:.3%}")
    print("Class order:", class_names)
    print("Confusion matrix:\n", cm)

    # 혼동행렬 이미지 저장
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=range(n_classes),
        yticks=range(n_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"Baseline MLP / Validation accuracy: {accuracy:.1%}",
    )

    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )

    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "baseline_confusion_matrix.png",
        dpi=200,
    )
    plt.close(fig)

    # 나중에 분석할 수 있도록 예측 결과도 저장
    np.savez(
        OUT_DIR / "baseline_val_predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
    )

    print("Saved:", OUT_DIR / "baseline_confusion_matrix.png")


if __name__ == "__main__":
    main()