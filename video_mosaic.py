"""모자이크 처리 및 결과 영상 저장."""
from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm

from face_detection import detect, extract_face_feature
from face_matching import assign_person, compare_boxes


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
def process_video(video_path, people, selected_ids):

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

    # 이전 얼굴 위치와 ID 저장
    previous_faces = {}
    # 모자이크 제외 대상의 ID 저장
    protected_ids = set(selected_ids)

    # 이전 프레임의 화면 정보 저장
    previous_gray = None

    scene_changed = False

    # 장면 전환 감지 기준값
    SCENE_CHANGE_THRESHOLD = 0.55

    # 얼굴이 사라져도 추적 정보를 유지할 프레임 수
    MAX_MISSING_FRAMES = 5

    with tqdm(total=total_frames) as pbar:

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # 현재 프레임을 흑백으로 변환
            current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # 이전 프레임과 현재 프레임 비교
            if previous_gray is not None:

                 # 화면 크기를 줄여 비교 속도 개선
                small_previous = cv2.resize(
                    previous_gray, (160, 90)
                )

                small_current = cv2.resize(
                    current_gray, (160, 90)
                )

                difference = cv2.absdiff(
                    small_previous,
                    small_current
                )
                # 일정 수준 이상 차이가 나는 픽셀 비율
                change_ratio = np.mean(difference > 40)
                # 장면 전환 감지
                scene_changed = False

                if change_ratio > SCENE_CHANGE_THRESHOLD:
                    scene_changed = True

                    print(
                        f"장면 전환 감지: "
                        f"{int(cap.get(cv2.CAP_PROP_POS_FRAMES))}"
                    )
                    # 이전 장면의 얼굴 위치 정보 초기화
                    previous_faces.clear()
            # 현재 프레임 정보 저장
            previous_gray = current_gray.copy()

            boxes = detect(frame)
            used_ids = set()
            current_faces = {}

            for box in boxes:

                feature = extract_face_feature(frame, box)

                # 1. 얼굴 특징값으로 기존 ID 검색
                person_id = assign_person(
                    feature,
                    people,
                    used_ids=used_ids,
                    threshold=0.45,
                    update_features=False
                )

                # 2. 얼굴 특징값으로 ID를 찾지 못하면
                # 이전 얼굴 위치를 이용해 보조적으로 검색
                if person_id is None and not scene_changed:

                    best_id = None
                    best_iou = 0

                    for old_id, data in previous_faces.items():
                        if old_id in used_ids:
                            continue
                        if data["missing"] > MAX_MISSING_FRAMES:
                            continue
                        iou = compare_boxes(
                            box,
                            data["box"]
                        )

                        # 모자이크 제외 대상은 위치 유사도 기준 완화
                        iou_threshold = (
                            0.20 if old_id in protected_ids else 0.30
                        )

                        if iou >= iou_threshold and iou > best_iou:
                            best_iou = iou
                            best_id = old_id
                    if best_id is not None:
                        person_id = best_id
                        print(f"이전 위치로 ID 복구: 사람 {person_id}")


                # 3. ID를 찾지 못한 얼굴은 모자이크
                if person_id is None:
                    hide(frame, box)
                    continue

                used_ids.add(person_id)

                # 현재 얼굴 위치와 ID 저장
                current_faces[person_id] = {
                    "box": box,
                    "missing": 0
                }

                # 4. 제외 대상으로 선택하지 않은 사람은 모자이크
                if person_id not in protected_ids:
                    hide(frame, box)

            # 5. 이전에 인식한 얼굴 정보 유지 및 모자이크 처리
            if not scene_changed:
                for old_id, data in previous_faces.items():
                    if old_id not in current_faces:
                        missing = data["missing"] + 1
                        if missing <= MAX_MISSING_FRAMES:
                            old_box = data["box"]
                            # 모자이크 제외 대상이 아닌 사람은
                            # 이전 얼굴 위치에도 모자이크 적용
                            if old_id not in protected_ids:
                                hide(frame, old_box)
                            current_faces[old_id] = {
                                "box": old_box,
                                "missing": missing
                            }

            previous_faces = current_faces

            writer.write(frame)
            pbar.update(1)

    cap.release()
    writer.release()

    if not Path(output_path).exists():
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
