"""초당 약 6회 얼굴을 분석해 제외 대상 선택 목록을 만든다."""
import cv2
from tqdm.auto import tqdm

from face_detection import detect, extract_face_feature
from face_matching import match_person, merge_people

MIN_DURATION_SEC = 2
SAMPLES_PER_SECOND = 6


def analyze_faces(video_path, on_progress=None):
    cap = cv2.VideoCapture(str(video_path))
    people = {}
    try:
        if not cap.isOpened():
            raise ValueError("동영상을 열 수 없습니다.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise ValueError("영상의 FPS 정보를 읽을 수 없습니다.")
        interval = max(1, round(fps / SAMPLES_PER_SECOND))
        index = 0
        with tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))) as progress:
            while cap.grab():
                if index % interval == 0:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError("영상 프레임을 읽을 수 없습니다.")
                    for box in detect(frame):
                        feature = extract_face_feature(frame, box)
                        if feature is None:
                            continue
                        pid = match_person(feature, people, threshold=0.46, margin=0.04)

                        if pid is None or index in people[pid]["seen"]:
                            pid = len(people) + 1
                            people[pid] = {"features": [], "seen": set(), "best_area": 0}
                            
                        person = people[pid]
                        person["seen"].add(index)
                        person["features"].append(feature)
                        person["features"] = person["features"][-30:]
                        x, y, r, d = box
                        area = (r - x) * (d - y)
                        if area > person["best_area"]:
                            person["best_area"] = area
                            person["best_face"] = frame[y:d, x:r].copy()
                index += 1
                progress.update()
                if on_progress:
                    on_progress(index, progress.total)
        if not index:
            raise ValueError("읽을 수 있는 영상 프레임이 없습니다.")
    finally:
        cap.release()

    merge_people(people)
    for data in people.values():
        data["duration"] = sum(min(interval, index - n) for n in data.pop("seen")) / fps
    return {pid: data for pid, data in people.items() if data["duration"] >= MIN_DURATION_SEC}
