#!/bin/bash
# 실험을 단계별로 돌림: p2 (설정마다 한 번) -> p3, p3_2 (시드 42, 43, 44)
# 사용: bash scripts/run_all.sh <단계>   (단계: 1 2 3 4 final 5)
# run 이름 모델 USE_TARGET LOWEST_GROUND NORMALIZE AUG_ROT_DEG DROPOUT WEIGHT_DECAY ADD_BACK_VIEW EVAL_TEST
# 단계마다 앞 단계에서 고른 설정을 그대로 이어받는다 (고른 결과는 아래에 적어 둠)
cd "$(dirname "$0")"   # scripts 폴더에서 실행
P=python   # conda activate shooting 한 상태에서 실행
export PYTHONIOENCODING=utf-8
STAGE=$1
setcfg(){
  sed -i "s/^MODEL_TYPE = \"[a-z]*\"/MODEL_TYPE = \"$2\"/; s/^USE_TARGET = [A-Za-z]*/USE_TARGET = $3/; s/^LOWEST_GROUND = [A-Za-z]*/LOWEST_GROUND = $4/; s/^NORMALIZE = [A-Za-z]*/NORMALIZE = $5/; s/^AUG_ROT_DEG = [0-9]*/AUG_ROT_DEG = $6/; s/^DROPOUT = [0-9.e-]*/DROPOUT = $7/; s/^WEIGHT_DECAY = [0-9.e-]*/WEIGHT_DECAY = $8/; s/^ADD_BACK_VIEW = [A-Za-z]*/ADD_BACK_VIEW = $9/; s/^EVAL_TEST = [A-Za-z]*/EVAL_TEST = ${10}/" config.py
}
run(){
  setcfg "$@"
  echo "===== $1"
  $P p2_create_dataset.py > ../results/$1_dataset_log.txt 2>&1
  for seed in 42 43 44; do
    sed -i "s/^EXP_NAME = \"[a-z0-9_]*\"/EXP_NAME = \"$1_s$seed\"/; s/^SEED = [0-9]*/SEED = $seed/" config.py
    $P p3_train_mlp.py > ../results/$1_s${seed}_train_log.txt 2>&1
    echo "  seed $seed: $(grep 'Best' ../results/$1_s${seed}_train_log.txt)"
    $P p3_2_evaluate.py > ../results/$1_s${seed}_eval_log.txt 2>&1
  done
}
# 1단계: 베이스라인 + 입력 표현
if [ "$STAGE" = 1 ]; then
  run baseline            mlp False False False 0 0.0 0.0 False False
  run exp1a_normalize     mlp False False True  0 0.0 0.0 False False
  run exp1b_foot_ground   mlp True  False True  0 0.0 0.0 False False
  run exp1c_lowest_ground mlp False True  True  0 0.0 0.0 False False
fi
# 1단계 결과: 1b(정규화 + 발=땅)가 1a보다 높음(차이 > 표준편차). 1b와 1c는 차이 < 표준편차 → 수업 방식인 1b 유지
# 2단계: 모델 구조 (1b 입력으로 MLP vs 1D CNN, MLP 쪽은 exp1b 결과)
if [ "$STAGE" = 2 ]; then
  run exp2_cnn            cnn True  False True  0 0.0 0.0 False False
fi
# 2단계 결과: CNN 평균이 MLP(1b)보다 낮음 → MLP 유지
# 3단계: 과적합 줄이기 (1b 입력 + MLP)
if [ "$STAGE" = 3 ]; then
  run exp3a_dropout       mlp True  False True  0 0.5 0.0  False False
  run exp3b_wd            mlp True  False True  0 0.0 1e-3 False False
  run exp3c_both          mlp True  False True  0 0.5 1e-3 False False
fi
# 3단계 결과: 3a(dropout)가 1b보다 높음(차이 > 표준편차). 3c(둘 다)는 3a와 차이 < 표준편차 → 더 단순한 3a 유지
# 4단계: 회전 증강 (1b 입력 + MLP + dropout)
if [ "$STAGE" = 4 ]; then
  run exp4a_rot15         mlp True  False True  15 0.5 0.0 False False
  run exp4b_rot30         mlp True  False True  30 0.5 0.0 False False
fi
# 4단계 결과: 4a(±15도)가 3a보다 높음(차이 > 두 실험 중 큰 표준편차). 4b(±30도)는 3a와 차이 < 표준편차
# → 최종 설정 = 1b 입력 + MLP + dropout 0.5 + 회전 증강 ±15도 (exp4a_rot15)
# final: 최종 설정으로 테스트를 처음 평가 (다시 학습하지 않고 저장된 모델로 p3_2만)
if [ "$STAGE" = final ]; then
  setcfg exp4a_rot15 mlp True False True 15 0.5 0.0 False True
  $P p2_create_dataset.py > /dev/null 2>&1
  for seed in 42 43 44; do
    sed -i "s/^EXP_NAME = \"[a-z0-9_]*\"/EXP_NAME = \"exp4a_rot15_s$seed\"/; s/^SEED = [0-9]*/SEED = $seed/" config.py
    $P p3_2_evaluate.py > ../results/exp4a_rot15_s${seed}_eval_log.txt 2>&1
  done
  grep "Balanced" ../results/exp4a_rot15_s4*_eval_log.txt
fi
# 5: 확인 실험 (테스트를 본 뒤). 정뒤 엎드려쏴 실패가 데이터 부족 탓인지 확인하려고
#    최종 설정에 뒤쪽 대각선 엎드려쏴 영상(3sAO)만 더한다. 최종 모델 선택에는 쓰지 않는다
if [ "$STAGE" = 5 ]; then
  run exp5_backview       mlp True  False True  15 0.5 0.0 True  True
  # 끝나면 config를 최종 설정(seed 42)으로 되돌림
  setcfg exp4a_rot15 mlp True False True 15 0.5 0.0 False True
  sed -i "s/^EXP_NAME = \"[a-z0-9_]*\"/EXP_NAME = \"exp4a_rot15_s42\"/; s/^SEED = [0-9]*/SEED = 42/" config.py
  $P p2_create_dataset.py > /dev/null 2>&1
fi
# 시드별 결과를 실험별 평균 ± 표준편차로 정리 (results/experiments_summary.csv)
$P p3_3_summarize.py
