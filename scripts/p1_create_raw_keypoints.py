# scripts/p1_create_raw_keypoints.py
"""
data/segments.csv에 적힌 구간(use=Y)만 잘라 MediaPipe 3D 키포인트를 추출한다.

베이스라인과 달라진 점
- 영상 전체 대신 segments.csv의 [start_sec, end_sec] 구간만 사용 (전환 동작·설명 장면 제외)
- crop 칸이 있으면 그 영역만 잘라서 포즈 추정 (옆에 서 있는 코치를 잡는 문제 해결)
- 구간마다 Pose 객체를 새로 만들어 앞 구간의 추적 상태가 넘어오지 않게 함
- 학습/검증용은 data/raw_keypoints/<class>/, 테스트용은 data/test_keypoints/<class>/ 에 저장
- 구간별 검출률을 results/extraction_report.csv 로 저장

저장 형식은 베이스라인과 같다: npz["data"] = (프레임 수*33, 6) [frame, landmark, x, y, z, visibility]
(pose_world_landmarks, y는 위쪽이 +가 되도록 뒤집음). 검출 실패 프레임은 베이스라인처럼 빠진다.
추가 키: image = (T,33,3) 원본 프레임 기준 정규화 이미지 좌표(x, y, visibility), frames, fps, video_id, start_sec, end_sec, crop

사용법
    python scripts/p1_create_raw_keypoints.py                       # data/raw_videos 의 영상 사용, 없으면 다운로드
    python scripts/p1_create_raw_keypoints.py --video_dir D:/videos  # 다른 폴더의 영상 사용
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEGMENTS_CSV = os.path.join(ROOT, "data", "segments.csv")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
OUT_DIRS = {
    "train": os.path.join(ROOT, "data", "raw_keypoints"),
    "test": os.path.join(ROOT, "data", "test_keypoints"),
}
REPORT_PATH = os.path.join(ROOT, "results", "extraction_report.csv")


def download_youtube(video_id, out_dir):
    """720p 이하 mp4 영상(소리 없음)을 받는다. 재현용이며 영상은 레포에 올리지 않는다."""
    from pytubefix import YouTube

    yt = YouTube(f"https://www.youtube.com/watch?v={video_id}")
    streams = [s for s in yt.streams.filter(file_extension="mp4", type="video")
               if s.resolution and int(s.resolution[:-1]) <= 720]
    stream = max(streams, key=lambda s: int(s.resolution[:-1]))
    stream.download(output_path=out_dir, filename=f"{video_id}.mp4")
    return os.path.join(out_dir, f"{video_id}.mp4")


def parse_crop(text):
    """'x0;y0;x1;y1' (0~1 정규화 좌표) -> tuple 또는 None"""
    if not text:
        return None
    return tuple(float(v) for v in text.split(";"))


def segment_name(seg):
    return f"{seg['video_id']}_{float(seg['start_sec']):g}-{float(seg['end_sec']):g}s"


def extract_segment(video_path, seg):
    import mediapipe as mp

    start, end = float(seg["start_sec"]), float(seg["end_sec"])
    crop = parse_crop(seg["crop"])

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

    rows, image_pts, frames = [], [], []
    n_total = 0
    for frame_idx in range(f_start, f_end):
        ok, frame = cap.read()
        if not ok:
            break
        n_total += 1
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = (0, 0, w, h) if crop is None else (
            int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h))
        roi = frame[y0:y1, x0:x1]

        res = pose.process(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        if not res.pose_world_landmarks:
            continue

        for i, lm in enumerate(res.pose_world_landmarks.landmark):
            rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])
        # 크롭 좌표 -> 원본 프레임 기준 정규화 좌표
        image_pts.append([[(x0 + lm.x * (x1 - x0)) / w, (y0 + lm.y * (y1 - y0)) / h, lm.visibility]
                          for lm in res.pose_landmarks.landmark])
        frames.append(frame_idx)

    cap.release()
    pose.close()

    out_dir = os.path.join(OUT_DIRS[seg["split"]], seg["class"])
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, segment_name(seg) + ".npz")
    np.savez(
        out_path,
        data=np.asarray(rows, dtype=np.float64).reshape(-1, 6),
        image=np.asarray(image_pts, dtype=np.float32).reshape(-1, 33, 3),
        frames=np.asarray(frames, dtype=np.int64),
        fps=fps,
        video_id=seg["video_id"],
        start_sec=start,
        end_sec=end,
        crop=seg["crop"],
    )
    return {
        "file": os.path.relpath(out_path, ROOT).replace("\\", "/"),
        "video_id": seg["video_id"],
        "split": seg["split"],
        "class": seg["class"],
        "view": seg["view"],
        "crop": seg["crop"],
        "frames_total": n_total,
        "frames_detected": len(frames),
        "detection_rate": round(len(frames) / n_total, 3) if n_total else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", default=RAW_VIDEO_DIR, help="<video_id>.mp4 영상이 있는 폴더")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    with open(SEGMENTS_CSV, encoding="utf-8-sig") as f:
        segments = [r for r in csv.DictReader(f) if r["use"] == "Y"]
    print(f"사용 구간: {len(segments)}개 / 영상: {len({s['video_id'] for s in segments})}개")

    os.makedirs(args.video_dir, exist_ok=True)
    video_paths = {}
    for vid in sorted({s["video_id"] for s in segments}):
        path = os.path.join(args.video_dir, f"{vid}.mp4")
        if not os.path.exists(path):
            print(f"다운로드: {vid}")
            path = download_youtube(vid, args.video_dir)
        video_paths[vid] = path

    report = []
    todo = []
    for s in segments:
        # 이미 추출한 구간은 건너뜀 (구간을 추가했을 때 새 구간만 추출하기 위해)
        out_path = os.path.join(OUT_DIRS[s["split"]], s["class"], segment_name(s) + ".npz")
        if os.path.exists(out_path):
            d = np.load(out_path)
            n_total = int(round((float(s["end_sec"]) - float(s["start_sec"])) * float(d["fps"])))
            report.append({
                "file": os.path.relpath(out_path, ROOT).replace("\\", "/"),
                "video_id": s["video_id"], "split": s["split"], "class": s["class"],
                "view": s["view"], "crop": s["crop"],
                "frames_total": n_total, "frames_detected": len(d["frames"]),
                "detection_rate": round(len(d["frames"]) / n_total, 3),
            })
        else:
            todo.append(s)
    print(f"이미 추출됨: {len(report)}개 / 새로 추출: {len(todo)}개")

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(extract_segment, video_paths[s["video_id"]], s): s for s in todo}
        for fut in as_completed(futures):
            r = fut.result()
            report.append(r)
            print(f"[{len(report):2d}/{len(segments)}] {r['file']}  "
                  f"검출 {r['frames_detected']}/{r['frames_total']} ({r['detection_rate']:.0%})")

    report.sort(key=lambda r: (r["split"], r["class"], r["file"]))
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0].keys()))
        w.writeheader()
        w.writerows(report)
    print(f"\n검출률 리포트 → {os.path.relpath(REPORT_PATH, ROOT)}")


if __name__ == "__main__":
    main()
