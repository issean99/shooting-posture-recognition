# 사격 자세 분류 (Shooting Posture Recognition)

AI & Machine Learning 기말 프로젝트입니다.
영상에서 MediaPipe로 3D 키포인트를 뽑고, 30프레임 단위로 MLP에 넣어서 소총 사격 자세 3가지를 분류합니다.

- `kneeling` 무릎쏴
- `sitting` 앉아쏴
- `prone` 엎드려쏴

## 설치

Python 3.11

```bash
conda create -n shooting python=3.11 -y
conda activate shooting
pip install -r requirements.txt
```

## 폴더 구성

```
shooting-posture-recognition/
├─ data/segments.csv      # 사용한 영상 ID, 구간, 라벨, 학습/테스트 구분
├─ data/raw_keypoints/    # 학습·검증용 키포인트
├─ data/test_keypoints/   # 테스트용 키포인트 (학습에 안 쓴 영상)
├─ scripts/config.py      # 실험 설정 (여기만 바꾸면 됨)
├─ scripts/run_all.sh     # 실험 단계별 실행
├─ checkpoints/           # 학습된 모델 (최종 모델: best_exp4a_rot15_s42.pth)
└─ results/               # 실험 결과 (점수, 혼동 행렬, 학습 곡선)
```

원본 영상은 저작권·개인정보 때문에 올리지 않았습니다. 키포인트만 있으면 아래 과정을 다시 돌릴 수 있습니다.

## 실행

### 1. 최종 모델로 결과 확인 (학습 없이)

```bash
python scripts/p1_2_post_processing.py   # 빈 프레임 채우기 + 발=땅 높이 보정
python scripts/p2_create_dataset.py      # 30프레임 시퀀스 만들기
python scripts/p3_2_evaluate.py          # 최종 모델로 검증·테스트 평가
```

검증 balanced accuracy 0.986, 테스트 0.887이 나옵니다 (보고서와 같음).

### 2. 직접 학습

```bash
python scripts/p1_2_post_processing.py
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
python scripts/p3_2_evaluate.py
```

- p3를 돌리면 `checkpoints`의 모델이 새로 학습한 모델로 바뀝니다.
- 같은 컴퓨터에서는 시드를 고정하면 점수가 똑같이 나옵니다. 다른 컴퓨터에서는 PyTorch 연산 차이 때문에 조금 다르게 나올 수 있습니다.
- 보고서의 실험을 전부 다시 돌릴 때는 `bash scripts/run_all.sh 1` 부터 `2`, `3`, `4`, `final`, `5` 순서로 실행합니다.

### 3. 실패 분석

```bash
python scripts/p5_failure_analysis.py    # 틀린 구간의 몸 각도, 확신도
python scripts/p5_3_back_view_split.py   # 정뒤 구간을 뺀 점수
```

### 4. 데모

```bash
python scripts/p4_predict.py
```

- 원본 영상이 `data/raw_videos/<영상 ID>.mp4`에 있어야 합니다. 유튜브 영상은 `python scripts/p1_create_raw_keypoints.py`를 실행하면 segments.csv의 ID로 받아집니다. 직접 찍은 영상(own01, own02)은 공개하지 않았습니다.
- 결과 영상은 `data/output/demo/`에 저장됩니다. 예측한 자세와 확신도를 화면에 표시하고, 맞으면 초록색, 틀리면 빨간색입니다.

## 결과

평가 지표는 balanced accuracy (클래스별 정답률의 평균)이고, 시드 42·43·44 평균 ± 표준편차입니다.

| 실험 | 바꾼 것 | 검증 | 결정 |
|---|---|---|---|
| 0 | 수업 베이스라인 그대로 | 0.655 ± 0.003 | 기준 |
| 1a | 몸 기준 정규화 | 0.959 ± 0.005 | 유지 |
| 1b | 1a + 발=땅 높이 보정 | 0.976 ± 0.005 | 유지 |
| 1c | 1a + 가장 낮은 관절=땅 | 0.974 ± 0.005 | 1b 유지 |
| 2 | 1D CNN | 0.971 ± 0.003 | MLP 유지 |
| 3a | Dropout 0.5 | 0.983 ± 0.003 | 유지 |
| 3b | Weight decay 0.001 | 0.975 ± 0.004 | 버림 |
| 3c | Dropout + Weight decay | 0.980 ± 0.006 | 3a 유지 |
| **4a** | **회전 증강 ±15°** | **0.987 ± 0.001** | **최종** |
| 4b | 회전 증강 ±30° | 0.982 ± 0.003 | 버림 |
| 5 | 뒤쪽 시점 영상 추가 (테스트 본 뒤 확인용) | 0.989 ± 0.003 | 선택에 안 씀 |

- 최종 모델 테스트: 0.887 ± 0.003
- 테스트 재현율 (시드 42): 무릎쏴 0.99, 앉아쏴 0.95, 엎드려쏴 0.73
- 많이 틀린 경우: 정뒤에서 찍은 엎드려쏴를 무릎쏴로, 다리가 가려진 앉아쏴를 엎드려쏴로
