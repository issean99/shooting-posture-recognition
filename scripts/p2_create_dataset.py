
from pathlib import Path
import json
import pandas as pd
import numpy as np

from config import USE_TARGET, LOWEST_GROUND, NORMALIZE, AUG_ROT_DEG, AUG_COPIES, ADD_BACK_VIEW, BACK_VIEW_VIDEOS

ROOT = Path(__file__).resolve().parent.parent
# p1_2_post_processing.py 결과를 읽는다
INPUT_DIR = ROOT / "data" / "processed" / "train"
TEST_DIR = ROOT / "data" / "processed" / "test"
OUTPUT_DIR = ROOT / "data" / "dataset"

# USE_TARGET, NORMALIZE 는 config.py 에서 설정
# False: 원본 키포인트(_raw.npy) / True: 높이 보정한 키포인트(_target.npy)
SUFFIX = "_target.npy" if USE_TARGET else "_raw.npy"
# 높이 보정을 쓰는 실험이면 정규화할 때 땅에서의 높이(y)를 지우지 않는다
KEEP_HEIGHT = USE_TARGET or LOWEST_GROUND

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
# val 영상 고정: 아래 split_videos 규칙으로 처음 데이터에서 고른 3개 영상.
# 학습 데이터를 추가하면(확인 실험 5) 규칙이 엎드려쏴 val 영상을 다른 것으로 바꾸므로,
# 모든 실험을 같은 val로 비교할 수 있게 고정했다. (None 으로 두면 규칙으로 다시 고른다)
FIXED_VAL_VIDEOS = ["wUZCf_5wbXM", "g-yNdK22JZQ", "qt1RUij4GIE"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)

def normalize_motion(motion):
    """
    실험 1a: 몸 기준 정규화
    MediaPipe world 좌표는 원점이 엉덩이 중심이지만 방향은 카메라 기준이다.
    → 같은 자세라도 어느 방향에서 찍었는지에 따라 x, z 숫자가 완전히 달라진다.
    1) 회전: 위아래(y축)를 기준으로 돌려서 왼쪽 엉덩이 → 오른쪽 엉덩이 방향이 항상 +x가 되게 한다
       (y축은 그대로 두므로 "몸이 누웠는지 섰는지" 정보는 유지된다)
    2) 크기: 몸통 길이(어깨 중심 ~ 엉덩이 중심)로 나눠서 키 차이를 없앤다
    실험 1b, 1c(KEEP_HEIGHT): 엉덩이 중심을 뺄 때 x, z만 빼고 y는 그대로 둔다
       → 엉덩이 중심을 빼면 y도 0이 되어 높이 보정이 의미가 없어지기 때문
    motion: (T, 33, 3) → (T, 33, 3)
    """
    LEFT_HIP, RIGHT_HIP = 23, 24
    LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12

    out = np.zeros_like(motion)

    for t in range(len(motion)):
        pts = motion[t]

        # 엉덩이 중심을 원점으로
        hip_center = (pts[LEFT_HIP] + pts[RIGHT_HIP]) / 2
        if KEEP_HEIGHT:
            hip_center[1] = 0   # 땅 기준 높이는 남김
        pts = pts - hip_center

        # 엉덩이 방향 벡터를 바닥(xz 평면)에 투영한 각도만큼 반대로 회전
        hip_vec = pts[RIGHT_HIP] - pts[LEFT_HIP]
        angle = np.arctan2(hip_vec[2], hip_vec[0])
        c, s = np.cos(-angle), np.sin(-angle)
        rot = np.array([[c, 0, -s],
                        [0, 1, 0],
                        [s, 0, c]])
        pts = pts @ rot.T

        # 몸통 길이로 크기 맞추기
        hip_mid = (pts[LEFT_HIP] + pts[RIGHT_HIP]) / 2
        shoulder_center = (pts[LEFT_SHOULDER] + pts[RIGHT_SHOULDER]) / 2
        torso = np.linalg.norm(shoulder_center - hip_mid)
        out[t] = pts / max(torso, 1e-6)

    return out


def set_lowest_ground(motion):
    """
    실험 1c: 프레임마다 가장 낮은 관절을 땅(y=0)으로 맞춘다
    (p1_2의 target은 발을 땅으로 보고 그 아래를 0으로 잘라 냄 → 엎드려쏴에서 팔꿈치가 잘림)
    """
    motion = motion.copy()
    motion[:, :, 1] -= motion[:, :, 1].min(axis=1, keepdims=True)
    return motion


def prepare_motion(path):
    motion = load_raw_keypoints(path)
    if LOWEST_GROUND:
        motion = set_lowest_ground(motion)
    if NORMALIZE:
        motion = normalize_motion(motion)
    return motion


def rotate_sequences(X, max_deg, rng):
    """
    실험 4: 회전 증강 (학습 데이터에만)
    카메라를 위/아래, 옆으로 조금 기울여서 찍은 것처럼 만든다.
    정규화로 수평 방향(y축 회전)은 이미 맞췄으므로 x축, z축 회전만 한다.
    시퀀스 하나(30프레임)에는 같은 각도를 쓴다.
    X: (N, SEQ_LENGTH, 99) → (N, SEQ_LENGTH, 99)
    """
    out = np.zeros_like(X)

    for n in range(len(X)):
        a = np.radians(rng.uniform(-max_deg, max_deg))   # x축 (앞뒤로 기울임)
        b = np.radians(rng.uniform(-max_deg, max_deg))   # z축 (옆으로 기울임)
        rot_x = np.array([[1, 0, 0],
                          [0, np.cos(a), -np.sin(a)],
                          [0, np.sin(a), np.cos(a)]])
        rot_z = np.array([[np.cos(b), -np.sin(b), 0],
                          [np.sin(b), np.cos(b), 0],
                          [0, 0, 1]])
        pts = X[n].reshape(-1, 33, 3)
        pts = pts @ (rot_z @ rot_x).T
        out[n] = pts.reshape(X[n].shape)

    return out


def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def get_video_id(path):
    # 파일 이름이 "<유튜브 영상 ID 11자리>_<시작>-<끝>s_p0_raw.npy" 형식
    return path.name[:11]


def count_sequences(path):
    # 이 파일에서 30프레임 시퀀스가 몇 개 나오는지
    T = len(np.load(path))
    return max(0, (T - SEQ_LENGTH) // STRIDE + 1)


def split_videos(class_dirs):
    """
    Split by video, not by individual sequence.
    한 영상에서 여러 구간을 잘랐기 때문에 파일 단위로 나누면
    같은 영상(같은 사람·장소)이 train과 val에 동시에 들어간다 → 영상 ID 단위로 나눈다.

    처음에는 무작위로 골랐더니 영상 길이 차이 때문에 val이 크게 치우쳤다
    (엎드려쏴 val 15개 vs 앉아쏴 val 506개).
    → 클래스마다 "시퀀스 수가 그 클래스 전체의 VAL_RATIO(20%)에 가장 가까운 영상"을 val로 정한다.
    한 영상이 두 클래스에 모두 있으면(예: 앉아쏴와 무릎쏴) 먼저 정해진 쪽을 따른다.
    """
    if FIXED_VAL_VIDEOS is not None:
        all_videos = {get_video_id(p) for d in class_dirs for p in d.glob(f"*{SUFFIX}")}
        val_videos = set(FIXED_VAL_VIDEOS)
        return all_videos - val_videos, val_videos

    val_videos = set()
    train_videos = set()

    for class_dir in class_dirs:
        # 영상별 시퀀스 수
        counts = {}
        for path in class_dir.glob(f"*{SUFFIX}"):
            vid = get_video_id(path)
            counts[vid] = counts.get(vid, 0) + count_sequences(path)

        if len(counts) < 2:
            raise ValueError(
                "Each class needs at least two videos "
                "for train/validation splitting."
            )

        already_val = [v for v in counts if v in val_videos]
        if not already_val:
            target = sum(counts.values()) * VAL_RATIO
            candidates = [v for v in sorted(counts) if v not in train_videos]
            best = min(candidates, key=lambda v: abs(counts[v] - target))
            val_videos.add(best)

        train_videos.update(v for v in counts if v not in val_videos)

    return train_videos, val_videos


def build_dataset():
    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []
    X_test, y_test = [], []
    # 각 시퀀스가 어느 파일의 몇 번째 프레임에서 왔는지 (실패 분석용)
    meta = {"train": [], "val": [], "test": []}

    train_videos, val_videos = split_videos(class_dirs)
    # 확인 실험 5용 뒤쪽 시점 영상은 ADD_BACK_VIEW = True 일 때만 학습에 넣는다
    if not ADD_BACK_VIEW:
        train_videos = train_videos - set(BACK_VIEW_VIDEOS)

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        all_paths = sorted(class_dir.glob(f"*{SUFFIX}"), key=lambda p: p.name.lower())  # 대소문자 무시 (OS마다 순서가 같게)

        train_paths = [p for p in all_paths if get_video_id(p) in train_videos]
        val_paths = [p for p in all_paths if get_video_id(p) in val_videos]

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len({get_video_id(p) for p in train_paths})} ({len(train_paths)} files)")
        print(f"  Val videos:   {len({get_video_id(p) for p in val_paths})} ({len(val_paths)} files)"
              f" {sorted({get_video_id(p) for p in val_paths})}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                motion = prepare_motion(path)
                
                # TODO (Optional):
                # 1. Design custom input features from motion data
                #    (e.g., joint angles, distances, or velocities).
                #
                # 2. Generate labels directly from motion data
                #    instead of using folder names.
                
                sequences = create_sequences(motion)

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

                for i in range(len(sequences)):
                    meta[split].append([path.name, i * STRIDE])

    # -----------------------------
    # Test set (학습에 쓰지 않은 채널·인물의 영상)
    # -----------------------------
    for class_dir in sorted(p for p in TEST_DIR.iterdir() if p.is_dir()):
        label = labels[class_dir.name]
        paths = sorted(class_dir.glob(f"*{SUFFIX}"), key=lambda p: p.name.lower())
        n_seq = 0

        for path in paths:
            sequences = create_sequences(prepare_motion(path))
            X_test.extend(sequences)
            y_test.extend([label] * len(sequences))
            for i in range(len(sequences)):
                meta["test"].append([path.name, i * STRIDE])
            n_seq += len(sequences)

        print(f"\nTest class: {class_dir.name}")
        print(f"  Test videos: {len({get_video_id(p) for p in paths})}, sequences: {n_seq}")

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)

    # 실험 4: 학습 데이터에만 회전한 복사본을 AUG_COPIES개 추가 (val, test는 그대로)
    if AUG_ROT_DEG > 0:
        rng = np.random.default_rng(42)
        X_aug = [X_train]
        for k in range(AUG_COPIES):
            X_aug.append(rotate_sequences(X_train, AUG_ROT_DEG, rng))
        X_train = np.concatenate(X_aug).astype(np.float32)
        y_train = np.tile(y_train, AUG_COPIES + 1)
        meta["train"] = meta["train"] * (AUG_COPIES + 1)
        print(f"\n회전 증강: ±{AUG_ROT_DEG}도, 복사본 {AUG_COPIES}개 → X_train {X_train.shape}")

    X_val = np.asarray(X_val, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.int64)
    y_test = np.asarray(y_test, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)
    np.save(OUTPUT_DIR / "X_test.npy", X_test)
    np.save(OUTPUT_DIR / "y_test.npy", y_test)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    # 어떤 영상이 train / val 에 들어갔는지 기록 (보고서·재현용)
    with open(OUTPUT_DIR / "split.json", "w", encoding="utf-8") as f:
        json.dump({"input": SUFFIX, "lowest_ground": LOWEST_GROUND, "normalize": NORMALIZE,
                   "aug_rot_deg": AUG_ROT_DEG, "aug_copies": AUG_COPIES,
                   "add_back_view": ADD_BACK_VIEW,
                   "train_videos": sorted(train_videos),
                   "val_videos": sorted(val_videos)}, f, indent=2)

    with open(OUTPUT_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("X_test: ", X_test.shape)
    print("y_test: ", y_test.shape)
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()
