"""
p4: 데모 영상 만들기
학습에 안 쓴 영상(테스트 구간)을 넣으면, 영상 위에 관절과 "예측 자세 + 확신도"를 그려서 mp4로 저장한다.

베이스라인 p4는 키포인트 파일 하나를 넣고 전체 평균으로 한 번만 예측했다 (+ viser 3D 뷰어, Unity CSV).
데모에서는 "시간에 따라 예측이 어떻게 바뀌는지"를 보여야 하므로
  1) 영상에서 바로 MediaPipe로 관절을 뽑고 (p1과 같은 설정)
  2) p1_2, p2와 똑같이 전처리한 뒤 (빈 프레임 채우기, 발=땅 높이 보정, 몸 기준 정규화)
  3) 매 프레임마다 "지금까지 최근 30프레임(1초)"으로 예측해서 화면에 표시한다.

화면 표시
  - 위쪽: 예측 자세와 확신도, 3자세 확률 막대
  - 정답은 segments.csv 의 test 구간에서 시간으로 찾는다. 맞으면 초록, 틀리면 빨강
    (구간 밖 = 자세를 바꾸는 중이거나 라벨이 없는 장면 → 흰색, 정답 "-")
  - 처음 1초(30프레임)는 아직 예측할 수 없어서 "판별 중"

실행: python scripts/p4_predict.py   (CLIPS 목록을 바꿔서 사용)
"""
import os
import sys
import json
import shutil
import subprocess

import csv

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from config import EXP_NAME, NORMALIZE, LOWEST_GROUND, USE_TARGET
from p1_create_raw_keypoints import parse_crop
from p1_2_post_processing import MAX_GAP, create_height_corrected_target
from p2_create_dataset import normalize_motion, set_lowest_ground
from p3_train_mlp import make_model

MODEL_PATH = os.path.join(ROOT, "checkpoints", f"best_{EXP_NAME}.pth")
LABEL_PATH = os.path.join(ROOT, "data", "dataset", "labels.json")
SEGMENTS_CSV = os.path.join(ROOT, "data", "segments.csv")
VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")     # <video_id>.mp4 가 있는 폴더 (레포에는 영상 없음)
OUT_DIR = os.path.join(ROOT, "data", "output", "demo")

SEQ_LENGTH = 30
OUT_W, OUT_H = 1280, 720   # 저장할 영상 크기 (세로 영상은 양옆을 검게 채움)
FONT_PATH = "C:/Windows/Fonts/malgunbd.ttf"   # 한글 글꼴 (없으면 기본 글꼴)

# 데모로 만들 구간: (영상 ID, 시작 초, 끝 초, 크롭, 출처)
# 모두 test 영상 (학습에 안 쓴 영상). 정답은 segments.csv 에서 찾는다
CLIPS = [
    ("own01", 8, 44, "", "직접 촬영"),        # 한 번에 무릎쏴 → 앉아쏴 → 엎드려쏴 (가로)
    ("own02", 6, 37, "", "직접 촬영"),        # 같은 순서, 세로 영상
    ("matut4eb1eE", 200, 212, "", "YouTube / Real World Reloading"),
    ("sX6KJ6KaYXQ", 50, 62, "", "YouTube / Jonathan Ocab"),
    ("z7BqqNIGjEA", 11, 23, "", "YouTube / NorthAmericanHunting"),
    ("matut4eb1eE", 600, 620, "", "YouTube / Real World Reloading"),   # 실패 장면: 정뒤 엎드려쏴
]

KOREAN = {"kneeling": "무릎쏴", "sitting": "앉아쏴", "prone": "엎드려쏴"}

# 관절 연결선 (MediaPipe POSE_CONNECTIONS 중 몸통·팔·다리만)
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
         (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32)]


def load_test_segments():
    """segments.csv 의 test 구간 → {영상 ID: [(시작 초, 끝 초, 자세), ...]}"""
    segments = {}
    with open(SEGMENTS_CSV, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test" and row["use"] == "Y":
                segments.setdefault(row["video_id"], []).append(
                    (float(row["start_sec"]), float(row["end_sec"]), row["class"]))
    return segments


def get_true_label(segments, video_id, sec):
    """그 시간이 들어 있는 test 구간의 자세. 구간 밖이면 None"""
    for start, end, label in segments.get(video_id, []):
        if start <= sec < end:
            return label
    return None


def run_pose(video_path, start, end, crop):
    """
    p1과 같은 설정으로 프레임마다 관절을 뽑는다.
    return: fps, world 리스트 (검출 실패 프레임은 None), image 리스트 (원본 프레임 기준 0~1 좌표)
    """
    import mediapipe as mp

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    f_start, f_end = int(round(start * fps)), int(round(end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    world_list, image_list = [], []
    for _ in range(f_start, f_end):
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = (0, 0, w, h) if crop is None else (
            int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h))
        roi = frame[y0:y1, x0:x1]

        res = pose.process(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        if not res.pose_world_landmarks:
            world_list.append(None)
            image_list.append(None)
            continue

        # y는 위쪽이 +가 되도록 뒤집음 (p1과 같음)
        world_list.append(np.array([[lm.x, -lm.y, lm.z] for lm in res.pose_world_landmarks.landmark]))
        image_list.append(np.array([[(x0 + lm.x * (x1 - x0)) / w, (y0 + lm.y * (y1 - y0)) / h, lm.visibility]
                                    for lm in res.pose_landmarks.landmark]))

    cap.release()
    pose.close()
    return fps, world_list, image_list


def make_pieces(world_list):
    """
    p1_2의 split_at_gaps와 같은 규칙:
    MAX_GAP 이하로 빠진 프레임은 앞뒤 값으로 채우고, 더 길게 빠지면 거기서 나눈다.
    return: [(시작 프레임 번호, (T,33,3) 배열), ...]
    """
    pieces = []
    current, current_start, last = [], None, None

    for i, pts in enumerate(world_list):
        if pts is None:
            continue
        if last is None:
            current, current_start = [pts], i
        else:
            missing = i - last - 1
            if missing <= MAX_GAP:
                for k in range(1, missing + 1):
                    t = k / (missing + 1)
                    current.append(world_list[last] * (1 - t) + pts * t)
                current.append(pts)
            else:
                pieces.append((current_start, np.array(current)))
                current, current_start = [pts], i
        last = i

    if current:
        pieces.append((current_start, np.array(current)))
    return pieces


def predict_frames(model, device, world_list, num_classes):
    """
    프레임마다 "그 프레임에서 끝나는 최근 30프레임"으로 예측한다.
    return: (프레임 수, 클래스 수) 확률. 예측할 수 없는 프레임은 nan
    """
    probs = np.full((len(world_list), num_classes), np.nan)

    for start, motion in make_pieces(world_list):
        if len(motion) < SEQ_LENGTH:
            continue
        # p1_2, p2와 같은 전처리
        if USE_TARGET:
            motion = create_height_corrected_target(motion)   # 발=땅 높이 보정 (실험 1b)
        if LOWEST_GROUND:
            motion = set_lowest_ground(motion)
        if NORMALIZE:
            motion = normalize_motion(motion)

        sequences = []
        for s in range(0, len(motion) - SEQ_LENGTH + 1):   # 데모는 1프레임씩 밀어서 매 프레임 예측
            sequences.append(motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99))
        X = torch.tensor(np.array(sequences), dtype=torch.float32).to(device)

        with torch.no_grad():
            p = torch.softmax(model(X), dim=1).cpu().numpy()

        for s in range(len(p)):
            probs[start + s + SEQ_LENGTH - 1] = p[s]

    return probs


def fit_to_canvas(frame):
    """영상을 비율 그대로 OUT_W x OUT_H 안에 맞추고 남는 곳은 검게 채운다.
    return: 캔버스, 영상이 놓인 위치 (x0, y0, 가로, 세로)"""
    h, w = frame.shape[:2]
    scale = min(OUT_W / w, OUT_H / h)
    fw, fh = int(w * scale), int(h * scale)
    x0, y0 = (OUT_W - fw) // 2, (OUT_H - fh) // 2
    canvas = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
    canvas[y0:y0 + fh, x0:x0 + fw] = cv2.resize(frame, (fw, fh))
    return canvas, (x0, y0, fw, fh)


def draw_frame(frame, box, image_pts, prob, id_to_label, true_label, source, sec, font, font_small):
    h, w = frame.shape[:2]
    bx, by, bw, bh = box   # 캔버스 안에서 원본 영상이 놓인 위치

    if prob is None or np.isnan(prob).any():
        pred = None
        color = (255, 255, 255)
    else:
        pred = id_to_label[int(prob.argmax())]
        if true_label is None:
            color = (255, 255, 255)
        elif pred == true_label:
            color = (60, 220, 60)
        else:
            color = (255, 60, 60)

    # 관절선 (OpenCV는 BGR)
    if image_pts is not None:
        bgr = (color[2], color[1], color[0])
        for a, b in BONES:
            if image_pts[a][2] > 0.3 and image_pts[b][2] > 0.3:
                pa = (bx + int(image_pts[a][0] * bw), by + int(image_pts[a][1] * bh))
                pb = (bx + int(image_pts[b][0] * bw), by + int(image_pts[b][1] * bh))
                cv2.line(frame, pa, pb, bgr, 3, cv2.LINE_AA)
        for i in (23, 24, 25, 26):   # 엉덩이·무릎 점
            if image_pts[i][2] > 0.3:
                cv2.circle(frame, (bx + int(image_pts[i][0] * bw), by + int(image_pts[i][1] * bh)), 5, bgr, -1, cv2.LINE_AA)

    # 위쪽 반투명 검은 띠
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 110), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    # 글자는 PIL로 (OpenCV는 한글을 못 씀)
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)

    if pred is None:
        draw.text((20, 15), "판별 중...", font=font, fill=(255, 255, 255))
    else:
        draw.text((20, 15), f"예측: {KOREAN[pred]}  {prob.max() * 100:.0f}%", font=font, fill=color)
    draw.text((20, 70), f"정답: {KOREAN[true_label] if true_label else '-'}", font=font_small, fill=(220, 220, 220))

    # 오른쪽 확률 막대
    for i in range(len(id_to_label)):
        name = id_to_label[i]
        y = 12 + i * 32
        value = 0.0 if pred is None else float(prob[i])
        draw.text((w - 420, y), KOREAN[name], font=font_small, fill=(255, 255, 255))
        draw.rectangle([w - 300, y + 6, w - 40, y + 26], outline=(180, 180, 180))
        draw.rectangle([w - 300, y + 6, w - 300 + int(260 * value), y + 26],
                       fill=color if name == pred else (150, 150, 150))

    # 아래쪽 출처와 시간
    draw.text((20, h - 40), f"출처: {source}   {sec:.1f}s", font=font_small, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def make_clip(model, device, id_to_label, segments, clip, font, font_small):
    video_id, start, end, crop_text, source = clip
    video_path = os.path.join(VIDEO_DIR, f"{video_id}.mp4")
    crop = parse_crop(crop_text)

    print(f"\n{video_id} {start}-{end}s")
    fps, world_list, image_list = run_pose(video_path, start, end, crop)
    probs = predict_frames(model, device, world_list, len(id_to_label))

    # 터미널에 요약 출력
    valid = probs[~np.isnan(probs).any(axis=1)]
    preds = [id_to_label[int(p.argmax())] for p in valid]
    print(f"  검출 {sum(p is not None for p in world_list)}/{len(world_list)} 프레임, 예측 {len(valid)} 프레임")
    for name in sorted(set(preds)):
        print(f"  {name}: {preds.count(name) / len(preds) * 100:.0f}%")

    # 두 번째로 영상을 읽으면서 그리기 (영상 전체를 메모리에 올리지 않기 위해)
    cap = cv2.VideoCapture(video_path)
    f_start = int(round(start * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{video_id}_{start}-{end}s.mp4")
    tmp_path = out_path.replace(".mp4", "_tmp.mp4")
    writer = None

    for i in range(len(world_list)):
        ok, frame = cap.read()
        if not ok:
            break
        frame, box = fit_to_canvas(frame)
        if writer is None:
            writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (OUT_W, OUT_H))

        sec = start + i / fps
        true_label = get_true_label(segments, video_id, sec)
        frame = draw_frame(frame, box, image_list[i], probs[i], id_to_label, true_label,
                           source, sec, font, font_small)
        writer.write(frame)

    cap.release()
    writer.release()

    # OpenCV가 만든 mp4(mp4v)는 윈도우 기본 플레이어·브라우저에서 안 열리는 경우가 많다
    # → ffmpeg가 있으면 H.264로 다시 저장 (없으면 그대로 둠)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp_path, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out_path], check=True)
        os.remove(tmp_path)
    else:
        os.replace(tmp_path, out_path)
        print("  (ffmpeg가 없어 mp4v로 저장: 재생이 안 되면 ffmpeg 설치 후 다시 실행)")
    print(f"  저장 → {os.path.relpath(out_path, ROOT)}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}

    # 학습 때와 같은 모델 구조 (config의 DROPOUT 사용)
    model = make_model(len(labels)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    print(f"Model: {os.path.relpath(MODEL_PATH, ROOT)}")

    try:
        font = ImageFont.truetype(FONT_PATH, 40)
        font_small = ImageFont.truetype(FONT_PATH, 24)
    except OSError:
        font = font_small = ImageFont.load_default()

    segments = load_test_segments()
    for clip in CLIPS:
        make_clip(model, device, id_to_label, segments, clip, font, font_small)


if __name__ == "__main__":
    main()
