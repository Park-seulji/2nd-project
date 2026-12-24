"""얼굴 특징과 위치 비교 및 인물 ID 할당."""
import numpy as np


# 두 얼굴 특징값의 유사도 계산
def compare_faces(feature1, feature2):
    feature1 = feature1 / (np.linalg.norm(feature1) + 1e-10)
    feature2 = feature2 / (np.linalg.norm(feature2) + 1e-10)

    return float(np.dot(feature1, feature2))


# 두 얼굴 영역의 위치 유사도(IoU) 계산
def compare_boxes(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def similarity(feature, samples):
    """가장 가까운 특징 최대 세 개의 평균으로 한 번의 오인식 영향을 줄인다."""
    scores = sorted((compare_faces(feature, f) for f in samples), reverse=True)
    return float(np.mean(scores[:3]))


def match_person(feature, people, threshold=0.48, margin=0.06):
    if feature is None or not people:
        return None
    ranked = sorted(
        ((similarity(feature, data["features"]), pid) for pid, data in people.items()),
        reverse=True,
    )
    score, pid = ranked[0]
    if not np.isfinite(score) or score < threshold:
        return None
    if len(ranked) > 1 and not score - ranked[1][0] >= margin:
        return None
    return pid


def merge_people(people):
    """함께 등장하지 않고 여러 샘플이 서로 일치하는 후보만 합친다."""
    for pid in list(people):
        if pid not in people:
            continue
        person = people[pid]
        features = person["features"]
        if len(features) < 2:
            continue
        for other_id in list(people):
            if other_id <= pid:
                continue
            other = people[other_id]
            if person["seen"] & other["seen"] or len(other["features"]) < 2:
                continue
            a = np.asarray(features)
            b = np.asarray(other["features"])
            a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-10)
            b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
            scores = a @ b.T
            if not np.isfinite(scores).all():
                continue
            if min(np.median(scores.max(axis=0)), np.median(scores.max(axis=1))) < 0.56:
                continue
            person["seen"].update(other["seen"])
            features.extend(other["features"])
            if other["best_area"] > person["best_area"]:
                person["best_area"] = other["best_area"]
                person["best_face"] = other["best_face"]
            del people[other_id]
