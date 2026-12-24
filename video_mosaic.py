"""모자이크 처리 및 결과 영상 저장."""
from pathlib import Path

from collections import deque

import cv2
import numpy as np
from tqdm.auto import tqdm

from video_tracking import FaceTracker


def hide(frame, box):
    """얼굴 중심은 완전히 모자이크하고 타원 바깥 테두리만 부드럽게 처리한다."""
    x, y, r, b = map(int, box)
    h, w = frame.shape[:2]
    if r <= x or b <= y:
        return
    cx, cy = (x+r)/2, (y+b)/2
    rx, ry = (r-x)*0.56 + 2, (b-y)*0.56 + 2
    edge = max(1, min(6, round(min(rx, ry)*0.045)))
    left, top = max(0, int(cx-rx)-edge), max(0, int(cy-ry)-edge)
    right, bottom = min(w, int(cx+rx)+edge+1), min(h, int(cy+ry)+edge+1)
    if left >= right or top >= bottom:
        return
    roi = frame[top:bottom, left:right]
    height, width = roi.shape[:2]
    step = max(6, round(max(rx, ry)/4))
    small = cv2.resize(roi, (max(1, round(width/step)), max(1, round(height/step))),
                       interpolation=cv2.INTER_AREA)
    blocks = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
    # 잘린 얼굴도 원래 중심 기준으로 계산해 화면 끝에서 가림이 밀리지 않게 한다.
    yy, xx = np.ogrid[top:bottom, left:right]
    radius = np.sqrt(((xx+0.5-cx)/rx)**2 + ((yy+0.5-cy)/ry)**2)
    alpha = np.clip(1 - (radius-1)*min(rx, ry)/edge, 0, 1)[..., None]
    roi[:] = np.rint(blocks*alpha + roi*(1-alpha)).astype(np.uint8)


def write_masked(writer, item):
    frame, masks = item
    for box in masks:
        hide(frame, box)
    writer.write(frame)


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
    # 약 0.3초만 보류한다. 고해상도에서는 추가 영상 버퍼를 약 64MiB로 제한한다.
    tracker.lookahead = min(round(fps*0.30), (64*1024*1024)//(width*height*4))
    pending = deque()
    try:
        with tqdm(total=total_frames) as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                pending.append((frame, tracker.step(frame)))
                if len(pending) > tracker.lookahead:
                    write_masked(writer, pending.popleft())
                pbar.update(1)
                if on_progress:
                    on_progress(pbar.n, total_frames)
            while pending:
                write_masked(writer, pending.popleft())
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
