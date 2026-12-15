# sec1_ai_ml
# 3D 포즈 기반 악기 연주 동작 분류

MediaPipe로 추출한 관절 좌표를 사용해 기타·피아노·바이올린
연주 동작을 분류합니다. 실제 연주와 에어 연주를 함께
인식하는 것을 목표로 했습니다.

## 1. 실행 환경 및 설치

- 운영체제: Windows
- Python: 3.12.16
- CPU에서도 실행할 수 있습니다.

저장소 주소: https://github.com/yerin-20245922/sec1_ai_ml

저장소를 다운로드한 후 프로젝트 최상위 폴더에서 실행합니다.
가상환경 사용을 권장합니다.

```bash
python -m pip install -r requirements.txt
```

## 2. 데이터와 최종 모델

- 학습·검증 데이터: data/dataset_exp11/
- 최종 모델: checkpoints/exp11_mlp.pth
- 모델 정의: scripts/p3_train_mlp_exp11.py
- 학습 구간: 1,904개
- 검증 구간: 425개
- 라벨: guitar=0, piano=1, violin=2

최종 모델은 상체 6관절의 상대 좌표와 Dropout을 사용하는 MLP입니다.
클래스별 재현율의 평균인 균형 정확도를 기준으로 선택했습니다.

scripts/experiments는 비교 실험 당시의 코드 기록입니다. 최종 실행은 scripts의 실험 11 관련 파일을 사용합니다. 보관 코드는 이동에 따른 경로 조정이 필요할 수 있습니다.

## 3. 학습

```bash
python scripts/p3_train_mlp_exp11.py
```

학습 결과는 checkpoints/best_mlp.pth에 저장됩니다.
제공된 최종 모델 exp11_mlp.pth와는 별도 파일입니다.

## 4. 최종 모델 평가

```bash
python scripts/p5_evaluate_exp11.py
```

제공된 exp11_mlp.pth와 dataset_exp11의 검증 데이터를 사용합니다.
혼동행렬과 예측 기록은 코드의 OUT_DIR 경로에 저장됩니다.

## 5. 새 영상으로 데모 생성

원본 영상과 데모 MP4는 저장소에 포함하지 않습니다.
사용자가 별도의 영상을 준비해야 합니다.
사용할 MP4를 data/test_videos/Test_1.mp4에 배치한 뒤 키포인트 추출 및 데모 코드를 실행하세요.

### 5-1. 키포인트 추출

scripts/p1_extract_test.py의 video_path를
입력 MP4의 전체 경로로 변경합니다.

```bash
python scripts/p1_extract_test.py
```

추출 결과는 data/test_keypoints/에 NPZ로 저장됩니다.

### 5-2. 예측 영상 생성

scripts/p4_predict_segments_exp11.py에서 아래를 지정합니다.

- VIDEO_PATH: 입력 MP4 경로
- KEYPOINT_PATH: 해당 영상에서 추출한 NPZ 경로
- MODEL_PATH: checkpoints/exp11_mlp.pth

```bash
python scripts/p4_predict_segments_exp11.py
```

예측 라벨·확신도가 표시된 MP4와 구간별 예측 JSON이
results/test_exp11/에 생성됩니다.

30개 검출 프레임을 보고 15프레임 간격으로 예측합니다.
출력 MP4에는 원본 음성이 포함되지 않습니다.
정답 자막은 코드가 자동 생성하지 않으며,
제출 데모에는 편집 과정에서 추가했습니다.

## 6. 결과 요약

최종 모델의 검증 결과:

| 지표 | 결과 |
|---|---:|
| 전체 정확도 | 67.5% |
| 균형 정확도 | 68.4% |
| 기타 재현율 | 39.0% |
| 피아노 재현율 | 95.7% |
| 바이올린 재현율 | 70.5% |

별도 촬영 에어 연주 테스트의 구간별 정확도:

- 테스트 1: 55.3% (52/94)
- 테스트 2: 64.8% (114/176)

테스트 평가는 동작 전환이 포함된 입력 구간을 제외했습니다.
동작 표현과 촬영 조건에 따라 성능 차이가 있으며,
기타·피아노·바이올린 사이의 혼동이 남아 있습니다.
확신도는 실제 정확도를 의미하지 않습니다.

## 7. 데이터 준비 및 재실행 순서

제공된 dataset_exp11을 사용하면 데이터 생성 없이
학습·평가를 실행할 수 있습니다.

원본 키포인트에서 데이터를 다시 만들 경우:

1. 실험 11에 사용한 클래스별 10개 NPZ를
   data/raw_keypoints/guitar, piano, violin에 준비합니다.
2. 원본 scripts/p2_create_dataset.py를 실행합니다.
3. 생성된 data/dataset의 구간 수와 검증 파일 목록을
   실험 11 기록과 대조합니다.
4. 일치하는 데이터를 data/dataset_exp11로 복사합니다.
5. 학습 → 평가 → 데모 순서로 실행합니다.

실험 13용 데이터 생성 코드는 최종 모델 재현에 사용하지 않습니다.
원본 영상에서 시작하는 경우에는 p1으로 키포인트를 먼저 추출합니다.
