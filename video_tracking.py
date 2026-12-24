"""얼굴 위치 추적과 모자이크 제외 판정을 분리한다."""
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np

from face_detection import detect, extract_face_feature
from face_matching import compare_boxes, match_person


@dataclass
class Track:
    box: tuple
    candidate: int | None = None
    confirmations: int = 0
    missing: int = 0
    last_selected: int | None = None
    grace: int = 0


def predict_box(previous, current, box):
    """얼굴 안의 특징점 이동 중앙값으로 다음 위치를 예측한다."""
    x, y, r, d = box
    points = cv2.goodFeaturesToTrack(previous[y:d, x:r], 25, 0.01, 4)
    if points is None or len(points) < 4:
        return box
    points += np.float32([x, y])
    moved, status, errors = cv2.calcOpticalFlowPyrLK(
        previous, current, points, None, winSize=(21, 21), maxLevel=2
    )
    valid = (status.ravel() == 1) & (errors.ravel() < 20)
    if valid.sum() < 4:
        return box
    offset = np.median((moved - points)[valid, 0], axis=0)
    if not np.isfinite(offset).all() or np.linalg.norm(offset) > max(r-x, d-y) * 0.5:
        return box
    h, w = current.shape
    dx, dy = map(round, offset)
    dx = max(-x, min(dx, w-r))
    dy = max(-y, min(dy, h-d))
    return x+dx, y+dy, r+dx, d+dy


class FaceTracker:
    def __init__(self, fps, people, selected_ids):
        self.people = people
        self.selected = set(selected_ids)
        self.limit = max(1, round(fps * 0.75))
        self.tracks = []
        self.previous = None
        self.history = deque(maxlen=max(2, round(fps * 0.4)))

    def step(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90))
        transition = False
        if self.previous is not None:
            diff = cv2.absdiff(self.history[-1], small)
            if np.mean(diff > 40) > 0.50:
                self.tracks.clear()
                self.history.clear()
            else:
                # 서서히 겹쳐 바뀌는 장면은 한 프레임 차이만으로 찾기 어렵다.
                base = self.history[0]
                if cv2.absdiff(base, small).mean() > 30:
                    correlation = cv2.matchTemplate(small, base, cv2.TM_CCOEFF_NORMED)[0, 0]
                    transition = correlation < 0.65
            for track in self.tracks:
                track.box = predict_box(self.previous, gray, track.box)
        self.history.append(small)
        self.previous = gray

        boxes = detect(frame)
        # 원본 프레임에서 전부 비교한 뒤에만 모자이크를 적용한다.
        ids = [
            match_person(extract_face_feature(frame, box), self.people)
            if self.selected else None for box in boxes
        ]
        return self.update(boxes, ids, transition=transition)

    def update(self, boxes, ids, transition=False):
        counts = Counter(ids)
        masks = []
        updated = []
        used = set()
        links = {}
        pairs = sorted(
            ((compare_boxes(box, track.box), i, j)
             for i, box in enumerate(boxes) for j, track in enumerate(self.tracks)),
            reverse=True,
        )
        for overlap, i, j in pairs:
            if overlap < 0.35:
                break
            if i not in links and j not in used:
                links[i] = j
                used.add(j)
        for i, (box, pid) in enumerate(zip(boxes, ids)):
            track = Track(tuple(box))
            if i in links:
                track = self.tracks[links[i]]
                track.box = tuple(box)
                track.missing = 0

            # 위치는 추적에만 사용한다. 중복, 겹침, 특징 추출 실패 시 즉시 가린다.
            unique = pid in self.selected and counts[pid] == 1 and all(
                i == j or compare_boxes(box, other) < 0.10
                for j, other in enumerate(boxes)
            )
            if unique:
                track.confirmations = track.confirmations + 1 if track.candidate == pid else 1
                track.candidate = pid
                track.missing = 0

                if track.last_selected != pid:
                    track.last_selected = None              

                if track.confirmations >= 3:
                    track.last_selected = pid
                    track.grace = 0

            else:
                if(
                    pid is None
                    and track.last_selected in self.selected
                    and track.grace < 2
                    and i in links
                ):
                    track.grace += 1
                else:
                    track.candidate = None
                    track.confirmations = 0
                    track.last_selected = None
                    track.grace = 0

            if track.last_selected not in self.selected:
                masks.append(track.box)
 
            updated.append(track)

        # 미등록 인물도 검출이 끊기면 예측한 위치에 가림을 유지한다.
        for j, track in enumerate(self.tracks):
            if j in used:
                continue
            track.missing += 1
            track.confirmations = 0
            track.candidate = None
            if track.missing <= (2 if transition else self.limit):
                masks.append(track.box)
                updated.append(track)
        self.tracks = updated
        return masks
