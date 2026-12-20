import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

# 학습/검증용과 테스트용 키포인트를 모두 처리한다
INPUT_DIRS = {
    "train": os.path.join(ROOT, "data", "raw_keypoints"),
    "test": os.path.join(ROOT, "data", "test_keypoints"),
}
OUT_DIR = os.path.join(ROOT, "data", "processed")

SAVE_UNITY_CSV = False   # Unity로 볼 때만 True
SHOW_VIEWER = False      # viser로 확인할 때만 True (실행하면 스크립트가 끝나지 않음)

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []
    frames = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)
        frames.append(int(f))

    return np.array(pts_seq), np.array(frames)   # (T,33,3), (T,)


MAX_GAP = 5   # 이 프레임 수 이하로 빠진 곳은 앞뒤 값으로 채운다


def split_at_gaps(seq, frames):
    """
    검출 실패로 프레임이 빠진 곳 처리.
    - 짧게 빠진 곳(MAX_GAP 이하): 앞뒤 프레임 사이를 직선으로 채움(선형 보간)
    - 길게 빠진 곳: 거기서 시퀀스를 나눔
      (빠진 프레임을 그냥 이어 붙이면 동작이 순간이동한 것처럼 됨)
    """
    pieces = []
    current = [seq[0]]

    for i in range(1, len(frames)):
        missing = frames[i] - frames[i - 1] - 1

        if missing == 0:
            current.append(seq[i])
        elif missing <= MAX_GAP:
            for k in range(1, missing + 1):
                t = k / (missing + 1)
                current.append(seq[i - 1] * (1 - t) + seq[i] * t)
            current.append(seq[i])
        else:
            pieces.append(np.array(current))
            current = [seq[i]]

    pieces.append(np.array(current))
    return pieces


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    count = 0

    for split, input_dir in INPUT_DIRS.items():
        # data/raw_keypoints/<class>/*.npz
        paths = sorted(glob(f"{input_dir}/*/*.npz"))
        print(f"[{split}] Found {len(paths)} raw keypoint files")

        for path in paths:
            class_name = os.path.basename(os.path.dirname(path))
            base = os.path.basename(path).replace(".npz", "")
            out_dir = os.path.join(OUT_DIR, split, class_name)
            os.makedirs(out_dir, exist_ok=True)

            # -------------------------------
            # 1) Load raw BlazePose sequence
            # -------------------------------
            raw_seq, frames = load_raw_keypoints(path)      # (T,33,3)

            # 프레임이 끊긴 곳에서 나눔 → base_p0, base_p1, ...
            pieces = split_at_gaps(raw_seq, frames)

            for k, piece in enumerate(pieces):
                name = f"{base}_p{k}"

                raw_out_path = os.path.join(out_dir, f"{name}_raw.npy")
                np.save(raw_out_path, piece)

                # ---------------------------------------
                # 2) Create height-corrected target (GT)
                # ---------------------------------------
                target_seq = create_height_corrected_target(piece)
                target_out_path = os.path.join(out_dir, f"{name}_target.npy")
                np.save(target_out_path, target_seq)

                if SAVE_UNITY_CSV:
                    export_unity_csv(target_seq, os.path.join(out_dir, f"{name}_target.csv"))

                count += 1

            if len(pieces) > 1:
                print(f"  {base}: 끊긴 곳 {len(pieces) - 1}군데 → {len(pieces)}조각")

    print(f"\nDone processing all keypoint files. ({count} pieces)")

    # IF you want to visualize the output
    if SHOW_VIEWER:
        vis = PoseViser(fps=30)
        raw = np.load(target_out_path)
        print(raw.shape)
        vis.play_sequence(raw)


if __name__ == "__main__":
    main()
