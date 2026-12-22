"""YOLO 얼굴 검출과 InsightFace 특징 추출."""
from functools import lru_cache

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis

from model_path import yolo_path

CONF = 0.20
PROVIDERS = ["CPUExecutionProvider"]


@lru_cache(maxsize=1)
def load_detector():
    weights = yolo_path()
    model = ort.InferenceSession(weights, providers=PROVIDERS)
    return model, model.get_inputs()[0]


@lru_cache(maxsize=1)
def load_face_app():
    app = FaceAnalysis(name="buffalo_l", providers=PROVIDERS)
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


# 얼굴 검출
def detect(frame):
    model, inp = load_detector()
    h, w = frame.shape[:2]

    H, W = [
        v if isinstance(v, int) else 640
        for v in inp.shape[-2:]
    ]

    scale = min(W / w, H / h)

    nw, nh = round(w * scale), round(h * scale)

    x, y = (W - nw) // 2, (H - nh) // 2

    canvas = np.full((H, W, 3), 114, np.uint8)

    canvas[y:y + nh, x:x + nw] = cv2.resize(
        frame,
        (nw, nh)
    )

    blob = cv2.dnn.blobFromImage(
        canvas,
        1 / 255.,
        swapRB=True
    )

    pred = model.run(
        None,
        {inp.name: blob}
    )[0][0]

    if pred.shape[0] == 5:
        pred = pred.T

    assert pred.shape[1] == 5, pred.shape

    rects, scores = [], []

    for cx, cy, bw, bh, score in pred[pred[:, 4] >= CONF]:

        l = max(0, round((cx - bw / 2 - x) / scale))
        t = max(0, round((cy - bh / 2 - y) / scale))
        r = min(w, round((cx + bw / 2 - x) / scale))
        b = min(h, round((cy + bh / 2 - y) / scale))

        if r > l and b > t:
            rects.append([l, t, r - l, b - t])
            scores.append(float(score))

    if not rects:
        return []

    ids = cv2.dnn.NMSBoxes(
        rects,
        scores,
        CONF,
        .45
    )

    return sorted(
        [l, t, l + rw, t + rh]
        for l, t, rw, rh in (
            rects[k]
            for k in np.asarray(ids).flatten()
        )
    )


# 얼굴 영역에서 특징값 추출
def extract_face_feature(frame, box):
    x1, y1, x2, y2 = box

    h, w = frame.shape[:2]

    # 얼굴 주변에 여유 공간 추가
    pad_x = int((x2 - x1) * 0.2)
    pad_y = int((y2 - y1) * 0.2)

    # 영상 범위를 벗어나지 않도록 조정
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)

    face_img = frame[y1:y2, x1:x2]

    if face_img.size == 0:
        return None

    # 얼굴 특징 추출
    faces = load_face_app().get(face_img)

    if not faces:
        return None

    # 가장 큰 얼굴의 특징값 반환
    face = max(
        faces,
        key=lambda f: (
            (f.bbox[2] - f.bbox[0]) *
            (f.bbox[3] - f.bbox[1])
        )
    )

    return face.embedding
