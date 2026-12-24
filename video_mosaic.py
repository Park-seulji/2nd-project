"""모자이크 처리 및 결과 영상 저장."""
from pathlib import Path

import cv2
from tqdm.auto import tqdm

from video_tracking import FaceTracker


# 모자이크 처리 함수
def hide(frame, box):
    x, y, r, b = box

    h, w = frame.shape[:2]

    dx = int((r - x) * 0.08) + 2
    dy = int((b - y) * 0.06) + 2

    roi = frame[
        max(0, y - dy):min(h, b + dy),
        max(0, x - dx):min(w, r + dx)
    ]

    if roi.size:
        step = max(6, round(max(roi.shape[:2]) / 8))

        for row in range(0, roi.shape[0], step):
            for col in range(0, roi.shape[1], step):

                tile = roi[
                    row:row + step,
                    col:col + step
                ]

                tile[:] = tile.mean(axis=(0, 1))


# 분석 단계에서 저장한 사람 정보를 이용해 모자이크 처리
def process_video(video_path, people, selected_ids, on_progress=None):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("동영상을 열 수 없습니다.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("영상 정보를 올바르게 읽을 수 없습니다.")

    output_path = str(
        Path(video_path).with_name(
            Path(video_path).stem + "_mosaic_result.mp4"
        )
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            "결과 영상 저장을 시작할 수 없습니다. 코덱을 확인하세요."
        )

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("영상 모자이크 처리 시작")
    print("분석된 사람 ID:", list(people.keys()))
    print("모자이크 제외 ID:", selected_ids)

    tracker = FaceTracker(fps, people, selected_ids)
    try:
        with tqdm(total=total_frames) as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                for box in tracker.step(frame):
                    hide(frame, box)
                writer.write(frame)
                pbar.update(1)
                if on_progress:
                    on_progress(pbar.n, total_frames)
    finally:
        cap.release()
        writer.release()

    if not Path(output_path).exists() or Path(output_path).stat().st_size == 0:
        raise RuntimeError("결과 영상 파일이 생성되지 않았습니다.")

    print("모자이크 처리 완료:", output_path)

    print(
        "파일 크기:",
        round(
            Path(output_path).stat().st_size / (1024 * 1024),
            2
        ),
        "MB"
    )

    return output_path
