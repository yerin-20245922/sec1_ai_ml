from pathlib import Path
import json

import cv2
import numpy as np
import torch

# 기존 코드의 모델과 키포인트 읽기 함수 사용
from p3_train_mlp import ActionMLP
from p4_predict import load_raw_keypoints


ROOT = Path(__file__).resolve().parent.parent

# 아래 두 경로를 실제 파일 경로로 변경
VIDEO_PATH = Path(r"C:\Users\yelin\Documents\GitHub\sec1_ai_ml\data\test_videos\Test_1.mp4")
KEYPOINT_PATH = Path(r"C:\Users\yelin\Documents\GitHub\sec1_ai_ml\data\test_keypoints\Test_1.npz")

# 최종 후보로 선택한 실험 11 모델
MODEL_PATH = ROOT / "checkpoints" / "exp05_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

# 결과 저장 폴더
OUT_DIR = ROOT / "results" / "test_exp05"

SEQ_LENGTH = 30
STRIDE = 15


def main():
    for path in [VIDEO_PATH, KEYPOINT_PATH, MODEL_PATH, LABEL_PATH]:
        if not path.is_file():
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")

    if KEYPOINT_PATH.suffix.lower() != ".npz":
        raise ValueError("키포인트 파일은 .npz 형식으로 지정해주세요.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 클래스 이름 불러오기
    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)

    id_to_label = {value: key for key, value in labels.items()}

    # 실험 05 모델 불러오기
    model = ActionMLP(num_classes=len(labels))
    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True,
        )
    )
    model.eval()

    # 관절 좌표와 원본 영상의 프레임 번호 불러오기
    motion = load_raw_keypoints(KEYPOINT_PATH)

    with np.load(KEYPOINT_PATH, allow_pickle=True) as data:
        rows = data["data"]

    frame_ids = np.unique(rows[:, 0].astype(int))

    if len(motion) != len(frame_ids):
        raise ValueError("관절 데이터와 프레임 번호 개수가 다릅니다.")

    if len(motion) < SEQ_LENGTH:
        raise ValueError("관절이 검출된 프레임이 30개 미만입니다.")

    if not np.isfinite(motion).all():
        raise ValueError("관절 좌표에 NaN 또는 무한대가 포함되어 있습니다.")

    # 30프레임씩 보고, 15프레임 간격으로 예측
    predictions = []

    with torch.no_grad():
        for start in range(
            0, len(motion) - SEQ_LENGTH + 1, STRIDE
        ):
            clip = motion[start:start + SEQ_LENGTH]

            x = torch.tensor(
                clip.reshape(1, SEQ_LENGTH, 99),
                dtype=torch.float32,
            )

            probabilities = torch.softmax(model(x), dim=1)[0]
            predicted_id = int(probabilities.argmax().item())

            # 해당 구간을 모두 관찰한 시점에 결과 표시
            end_frame = int(
                frame_ids[start + SEQ_LENGTH - 1]
            )

            predictions.append(
                (
                    end_frame,
                    id_to_label[predicted_id],
                    float(probabilities[predicted_id].item()),
                )
            )

    # 원본 영상 열기
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("영상의 FPS 또는 해상도를 확인할 수 없습니다.")

    output_path = OUT_DIR / f"{VIDEO_PATH.stem}_predicted.mp4"

    # 출력 영상 생성
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("출력 영상 파일을 생성할 수 없습니다.")

    frame_index = 0
    prediction_index = 0
    current_label = "Waiting..."
    current_confidence = None

    print("예측 결과를 영상에 표시하는 중입니다.")

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            # 현재 시점까지 계산된 가장 최근 예측 사용
            while (
                prediction_index < len(predictions)
                and predictions[prediction_index][0] <= frame_index
            ):
                _, current_label, current_confidence = (
                    predictions[prediction_index]
                )
                prediction_index += 1

            # OpenCV 기본 글꼴을 사용하므로 영상 자막은 영어로 표시
            text = f"Prediction: {current_label}"

            if current_confidence is not None:
                text += f"  ({current_confidence:.1%})"

            scale = max(1.0, width / 700)
            thickness = max(1, round(scale * 2))
            position = (20, max(35, int(height * 0.07)))

            # 검은색 테두리
            cv2.putText(
                frame,
                text,
                position,
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (0, 0, 0),
                thickness + 3,
                cv2.LINE_AA,
            )

            # 노란색 글자
            cv2.putText(
                frame,
                text,
                position,
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (0, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

            writer.write(frame)
            frame_index += 1

    finally:
        cap.release()
        writer.release()

    # 구간별 예측을 별도 파일로 기록
    records = [
        {
            "frame": frame,
            "time_seconds": frame / fps,
            "label": label,
            "confidence": confidence,
        }
        for frame, label, confidence in predictions
    ]

    record_path = OUT_DIR / f"{VIDEO_PATH.stem}_predictions.json"

    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print("처리가 완료됐습니다.")
    print("결과 영상:", output_path)
    print("예측 기록:", record_path)


if __name__ == "__main__":
    main()