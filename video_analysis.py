"""인물별 얼굴 정보 수집."""
import cv2
from tqdm.auto import tqdm

from face_detection import detect, extract_face_feature
from face_matching import assign_person

MIN_DURATION_SEC = 2


# 동영상 전체를 분석해서 사람별 얼굴 정보 수집
def analyze_faces(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("동영상을 열 수 없습니다.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        cap.release()
        raise ValueError("영상의 FPS 정보를 읽을 수 없습니다.")

    # 영상에서 초당 약 3장씩 분석
    sample_interval = max(1, round(fps / 3))

    people = {}
    frame_idx = 0

    print("동영상 얼굴 분석 시작")

    with tqdm(total=total_frames) as pbar:

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # 설정한 간격의 프레임만 분석
            if frame_idx % sample_interval == 0:

                boxes = detect(frame)

                # 같은 프레임에서 중복 번호 방지
                used_ids = set()

                for box in boxes:

                    feature = extract_face_feature(frame, box)

                    person_id = assign_person(
                        feature,
                        people,
                        used_ids=used_ids
                    )

                    if person_id is None:
                        continue

                    used_ids.add(person_id)

                    person = people[person_id]

                    # 등장 프레임 수 기록
                    person["frames"] += 1

                    # 최초 등장 및 마지막 등장 시간
                    current_time = frame_idx / fps

                    if "first_seen" not in person:
                        person["first_seen"] = current_time

                    person["last_seen"] = current_time

                    # 가장 크게 검출된 얼굴 이미지 저장
                    x1, y1, x2, y2 = box

                    face_img = frame[y1:y2, x1:x2].copy()

                    face_area = (x2 - x1) * (y2 - y1)

                    if face_area > person.get("best_area", 0):
                        person["best_area"] = face_area
                        person["best_face"] = face_img

            frame_idx += 1
            pbar.update(1)

    cap.release()

    # 실제 분석된 프레임을 기준으로 등장 시간 계산
    for person in people.values():
        person["duration"] = (
            person["last_seen"] - person["first_seen"]
            + sample_interval / fps
        )

    # 최소 등장 시간 이상인 사람만 남김
    visible_people = {
        person_id: data
        for person_id, data in people.items()
        if data["duration"] >= MIN_DURATION_SEC
    }

    print("얼굴 분석 완료")
    print("전체 인식 인원:", len(people))
    print("2초 이상 등장한 인원:", len(visible_people))

    return visible_people
