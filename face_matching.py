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


# 얼굴 특징값을 비교해서 사람 번호 부여
def assign_person(
    feature,
    people,
    used_ids=None,
    threshold=0.45,
    update_features=True
):

    if feature is None:
        return None

    best_id = None
    best_score = -1

    # 기존 사람들의 얼굴 특징값과 각각 비교
    for person_id, data in people.items():

        if used_ids is not None and person_id in used_ids:
            continue

        for saved_feature in data["features"]:

            score = compare_faces(
                feature,
                saved_feature
            )

            if score > best_score:
                best_score = score
                best_id = person_id

        # 모든 비교가 끝난 후 최고 유사도 출력
        print(
            f"가장 높은 얼굴 유사도 : {best_score:.3f}, "
            f"비교 대상 ID: {best_id}"
        )

    # 기존 사람과 유사도가 충분히 높으면 기존 번호 사용
    if best_id is not None and best_score >= threshold:

        if update_features:
            people[best_id]["features"].append(feature)

            people[best_id]["features"] = (
                people[best_id]["features"][-30:]
            )

        return best_id

    # 새로운 사람 등록은 분석 단계에서만 수행
    if not update_features:
        return None

    new_id = max(people.keys(), default=0) + 1

    people[new_id] = {
        "features": [feature],
        "frames": 0
    }

    return new_id
