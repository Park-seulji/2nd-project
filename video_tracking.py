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
    # 아직 출력하지 않은 누락 프레임의 가림 목록과 해당 인덱스
    gaps: deque | None = None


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
    if moved is None or status is None or errors is None:
        return box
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


def profile_boxes(frame):
    """좌우 반전 검출에서 새로 찾은 얼굴만 원본 좌표로 더한다."""
    boxes = list(detect(frame))
    width = frame.shape[1]
    for x, y, r, b in detect(cv2.flip(frame, 1)):
        box = (width-r, y, width-x, b)
        if all(compare_boxes(box, other) < 0.30 for other in boxes):
            boxes.append(box)
    return boxes


def is_cut(before, after):
    # 비슷한 색의 배경으로 전환해도 화면 구성까지 달라졌는지 확인한다.
    diff = cv2.absdiff(before, after)
    ratio = np.mean(diff > 40)
    if ratio > 0.50:
        return True
    if ratio < 0.30 or diff.mean() < 32:
        return False
    return cv2.matchTemplate(before, after, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.50


def stabilize(predicted, detected):
    """작은 흔들림만 줄인다. 현재 검출 좌표에서 각 변의 3% 이내로 제한한다."""
    current = np.asarray(detected, dtype=float)
    delta = np.asarray(predicted) - current
    w, h = current[2:] - current[:2]
    limit = np.array([w, h, w, h]) * 0.03
    return tuple(map(int, np.rint(current + np.clip(delta * 0.4, -limit, limit))))


def fill_gap(track, current_gray, current_box):
    """다시 발견된 얼굴에서 역추적한다. 기존 보호 영역은 지우지 않는다."""
    if not track.gaps or current_gray is None:
        return
    back = current_box
    for gray, masks, index in reversed(track.gaps):
        back = predict_box(current_gray, gray, back)
        current_gray = gray
        forward = masks[index]
        if compare_boxes(forward, back) < 0.45:
            break
        # 양쪽 추정이 맞는 구간에만 보간된 위치까지 보호 범위를 넓힌다.
        x, y, r, b = forward
        l, t, u, v = back
        masks[index] = (min(x, l), min(y, t), max(r, u), max(b, v))
    track.gaps.clear()


class FaceTracker:
    def __init__(self, fps, people, selected_ids):
        self.people = people
        self.selected = set(selected_ids)
        self.limit = max(1, round(fps * 0.75))
        self.lookahead = 0  # 저장 단계에서만 짧은 역추적 사용
        self.tracks = []
        self.previous = None
        self.history = deque(maxlen=max(2, round(fps * 0.4)))

    def step(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90))
        transition = False
        if self.previous is not None:
            if is_cut(self.history[-1], small):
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

        boxes = profile_boxes(frame)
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
                if track.missing and not transition:
                    fill_gap(track, self.previous, tuple(box))
                track.gaps = None
                if not track.missing and compare_boxes(box, track.box) > 0.75:
                    track.box = stabilize(track.box, box)
                else:
                    track.box = tuple(box)
                track.missing = 0

            # 서로 다른 인물로 인식된 가벼운 겹침만 허용한다.
            # 같은 번호가 중복되거나 얼굴 구분이 불확실하면 즉시 보호한다.
            unique = pid in self.selected and counts[pid] == 1
            for j, other in enumerate(boxes):
                if not unique or i == j:
                    continue
                overlap = compare_boxes(box, other)
                if overlap >= 0.10:
                    stable = track.candidate == pid and track.confirmations >= 5
                    distinct = ids[j] is not None and ids[j] != pid and counts[ids[j]] == 1
                    if overlap >= 0.22 or not (stable and distinct):
                        unique = False
            if unique:
                track.confirmations = track.confirmations + 1 if track.candidate == pid else 1
                track.candidate = pid
            else:
                track.candidate = None
                track.confirmations = 0
            if track.confirmations < 3:
                masks.append(track.box)
            updated.append(track)

        # 누락된 얼굴은 공개 이력을 초기화하고 이동 예측 위치를 가린다.
        for j, track in enumerate(self.tracks):
            if j in used:
                continue
            track.missing += 1
            track.confirmations = 0
            track.candidate = None
            if transition:
                track.gaps = None
            if track.missing <= (2 if transition else self.limit):
                if self.lookahead and not transition and self.previous is not None:
                    if track.gaps is None:
                        track.gaps = deque(maxlen=self.lookahead)
                    track.gaps.append((self.previous, masks, len(masks)))
                masks.append(track.box)
                updated.append(track)
        self.tracks = updated
        return masks
