# scripts/config.py
"""
실험 설정을 한 곳에 모아 둔 파일.
p2 → p3 → p3_2 가 모두 이 값을 읽는다. 실험을 바꿀 때는 여기만 고치면 된다.
(scripts/run_all.sh 가 아래 표대로 값을 바꿔 가며 전부 돌린다)

실험 순서: 데이터 표현(입력) → 모델 구조 → 과적합 → 증강 → 최종 테스트 → 확인 실험
고르는 규칙: 시드 3개(42, 43, 44) 검증 balanced accuracy 평균으로 비교.
             평균 차이가 표준편차보다 작으면 같다고 보고 이전(더 단순한) 설정을 유지.
             테스트는 최종 모델을 고른 뒤에만 본다 (EVAL_TEST).

| 실험                       | EXP_NAME            | 바꾼 값                                   |
|----------------------------|---------------------|-------------------------------------------|
| 0 베이스라인 (수업 코드)   | baseline            | NORMALIZE = False                         |
| 1a 몸 기준 정규화          | exp1a_normalize     | NORMALIZE = True                          |
| 1b 정규화 + 발=땅 (p1_2)   | exp1b_foot_ground   | 1a + USE_TARGET = True                    |
| 1c 정규화 + 가장 낮은 관절=땅 | exp1c_lowest_ground | 1a + LOWEST_GROUND = True              |
| 2 1D CNN                   | exp2_cnn            | 1단계에서 고른 입력 + MODEL_TYPE = "cnn"  |
| 3a dropout                 | exp3a_dropout       | DROPOUT = 0.5                             |
| 3b weight decay            | exp3b_wd            | WEIGHT_DECAY = 1e-3                       |
| 3c 둘 다                   | exp3c_both          | DROPOUT = 0.5, WEIGHT_DECAY = 1e-3        |
| 4a 회전 증강 ±15도         | exp4a_rot15         | AUG_ROT_DEG = 15                          |
| 4b 회전 증강 ±30도         | exp4b_rot30         | AUG_ROT_DEG = 30                          |
| 5 확인: 뒤쪽 시점 추가     | exp5_backview       | 최종 설정 + ADD_BACK_VIEW = True          |

결과 이름 뒤에 시드가 붙는다 (예: exp1a_normalize_s42)
"""

EXP_NAME = "exp4a_rot15_s42"   # 결과 파일 이름 (results/<EXP_NAME>_..., checkpoints/best_<EXP_NAME>.pth)

# p3: 학습 시드 (같은 설정을 시드 42, 43, 44로 세 번 돌림)
SEED = 42

# p3_2: 테스트 평가 여부 (최종 모델을 고른 뒤에만 True)
EVAL_TEST = True

# p3: 모델 종류
MODEL_TYPE = "mlp"   # "mlp": 30프레임을 한 줄로 펴서 MLP / "cnn": 시간축으로 1D CNN

# p2: 입력 데이터
USE_TARGET = True   # True: p1_2에서 높이 보정한 키포인트(_target.npy) 사용 (발=땅, 땅 아래는 0으로 자름)
LOWEST_GROUND = False  # True: 프레임마다 가장 낮은 관절을 땅(y=0)으로 맞춤 (실험 1c)
NORMALIZE = True     # True: 좌표를 몸 방향 기준으로 돌리고 몸통 길이로 크기를 맞춤 (실험 1a)

# p2: 회전 증강 (학습 데이터에만, NORMALIZE = True 일 때 사용)
AUG_ROT_DEG = 15      # 0이면 증강 안 함. 예) 15 → x축, z축으로 -15~+15도 사이 무작위 회전
AUG_COPIES = 2       # 회전한 복사본 개수 (학습 데이터가 1 + AUG_COPIES 배가 됨)

# p2: 뒤쪽 시점 학습 데이터 (실험 5)
# 확인 실험 5에서만 넣는 뒤쪽 시점 영상. False 이면 학습에서 뺀다 (실험 0~4는 False)
ADD_BACK_VIEW = False
BACK_VIEW_VIDEOS = ["3sAOniU5VJ4"]

# p3: 과적합 줄이기 (실험 3)
DROPOUT = 0.5        # 은닉층 뒤 Dropout 비율. 0이면 사용 안 함
WEIGHT_DECAY = 0.0   # Adam weight decay (L2 규제). 0이면 사용 안 함
