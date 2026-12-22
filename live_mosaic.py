"""ESP32-CAM의 MJPEG 영상을 PC에서 실시간으로 처리한다."""
from functools import lru_cache
from hashlib import sha256
from ipaddress import IPv4Address
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests

from model_path import yolo_path
from face_detection import extract_face_feature
from face_matching import compare_faces


def camera_url(address):
    address = address.strip()
    if "://" not in address:
        address = "http://" + address
    try:
        url = urlsplit(address)
        ip = IPv4Address(url.hostname)
        if url.scheme != "http" or url.netloc not in (str(ip), f"{ip}:80"):
            raise ValueError
        if url.path not in ("", "/") or url.query or url.fragment:
            raise ValueError
    except ValueError:
        raise ValueError("보드의 IP 또는 기본 주소를 입력하세요. 예: http://192.168.0.10/") from None
    return f"http://{ip}/"


@lru_cache(maxsize=1)
def load_net():
    weights = yolo_path()
    digest = sha256(Path(weights).read_bytes()).hexdigest()
    if digest != "fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046":
        raise ValueError("YOLO 모델 버전과 다운로드 상태를 확인하세요.")
    return cv2.dnn.readNetFromONNX(weights)


def detect(frame, conf=.28):
    h,w = frame.shape[:2]
    size = 512
    s = size/max(h,w)
    canvas = np.full((size,size,3),114,np.uint8)
    resized = cv2.resize(frame,(round(w*s),round(h*s)))
    canvas[:len(resized),:resized.shape[1]] = resized
    blob = cv2.dnn.blobFromImage(canvas,1/255,swapRB=True)
    net = load_net()
    net.setInput(blob)
    rows = net.forward()[0].T
    rows = rows[rows[:,4]>conf]
    if not len(rows): return []
    xywh = rows[:,:4].copy()/s
    xywh[:,:2] -= xywh[:,2:]/2
    keep = cv2.dnn.NMSBoxes(xywh.tolist(),rows[:,4].tolist(),conf,.4)
    boxes = []
    for i in np.asarray(keep).flatten():
        x,y,a,b = xywh[i]
        rect = max(0,int(x)),max(0,int(y)),min(w,int(x+a)),min(h,int(y+b))
        if rect[2]-rect[0]>4 and rect[3]-rect[1]>4: boxes.append(rect)
    return sorted(boxes)

def iou(a,b):
    area = lambda r:(r[2]-r[0])*(r[3]-r[1])
    overlap = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return overlap/(area(a)+area(b)-overlap)

# ID는 한 세션 안에서 재사용하지 않는다. 양쪽에서 유일하게 매칭될 때만 유지한다.
class Tracks:
    def __init__(self):
        self.seq = 0
        self.old = {}
        self.visible = set()
        self.people = {}
        self.missing = {}

    def step(self, boxes, frame, gap=False):
        if gap:
            self.old.clear()
            self.missing.clear()

        result = {}
        used_ids = set()

        # 현재 검출된 얼굴의 특징값 추출
        for box in boxes:
            feature = extract_face_feature(frame, box)

            best_id = None
            best_score = -1

            # 기존 인물의 특징값과 비교
            if feature is not None:
                for person_id, features in self.people.items():
                    if person_id in used_ids:
                        continue

                    score = max(
                        compare_faces(feature, old_feature)
                        for old_feature in features
                    )

                    if score > best_score:
                        best_score = score
                        best_id = person_id

            # 특징값으로 기존 인물 확인
            if best_id is not None and best_score >= 0.45:
                person_id = best_id

            else:
                # 이전 위치와 비교
                candidates = [
                    (iou(old_box, box), old_id)
                    for old_id, old_box in self.old.items()
                    if old_id not in used_ids
                    and self.missing.get(old_id, 0) <= 1.5
                ]

                candidates.sort(reverse=True)

                if candidates and candidates[0][0] >= 0.42:
                    person_id = candidates[0][1]
                else:
                    self.seq += 1
                    person_id = self.seq

            used_ids.add(person_id)
            result[person_id] = box
            self.missing[person_id] = 0

            # 새로운 특징값 저장
            if feature is not None:
                features = self.people.setdefault(person_id, [])
                features.append(feature)
                self.people[person_id] = features[-30:]

        # 검출되지 않은 인물의 마지막 위치와 시간 유지
        now = monotonic()

        for person_id in list(self.old):
            if person_id not in result:
                self.missing[person_id] = (
                    self.missing.get(person_id, now) or now
                )

        # 일정 시간이 지난 위치 정보 삭제
        for person_id in list(self.missing):
            if person_id in result:
                continue

            if now - self.missing[person_id] > 1.5:
                self.missing.pop(person_id, None)
                self.old.pop(person_id, None)

        # 이전 위치와 현재 위치 합치기
        self.old.update(result)

        return result


def paint(frame, tracks, visible, labels=True):
    out = frame.copy()
    height, width = out.shape[:2]

    for k, b in tracks.items():
        if k in visible:
            continue

        x, y, r, d = map(int, b)

        a = int((r - x) * 0.22)
        c = int((d - y) * 0.25)

        # 프레임 범위 안으로 좌표 제한
        x1 = max(0, x - a)
        y1 = max(0, y - c)
        x2 = min(width, r + a)
        y2 = min(height, d + c)

        roi = out[y1:y2, x1:x2]

        if roi.size == 0:
            continue

        tiny = cv2.resize(
            roi,
            (6, 7),
            interpolation=cv2.INTER_AREA
        )

        out[y1:y2, x1:x2] = cv2.resize(
            tiny,
            (x2 - x1, y2 - y1),
            interpolation=cv2.INTER_NEAREST
        )

    if labels:
        for k, (x, y, r, d) in tracks.items():
            color = (100, 230, 80) if k in visible else (0, 180, 255)
            cv2.rectangle(out, (x, y), (r, d), color, 2)
            cv2.putText(out, str(k), (x, max(18, y - 5)), 0, .65, color, 2)

    return out

def frames(url):
    # 수업 코드가 각 JPEG 앞에 보낸 길이만큼 정확히 읽는다.
    with requests.get(url,stream=True,timeout=(4,4)) as response:
        response.raise_for_status()
        if 'multipart/x-mixed-replace' not in response.headers.get('Content-Type','').lower():
            raise ValueError('카메라 기본 주소의 MJPEG 응답이 필요합니다.')
        raw = response.raw
        while True:
            line = raw.readline(128)
            if line == b'\r\n': continue
            if line.strip()!=b'--frame': raise IOError('영상 연결 종료 또는 잘못된 경계')
            length = 0
            for _ in range(12):
                line = raw.readline(512)
                if line == b'\r\n': break
                if line.lower().startswith(b'content-length:'):
                    length = int(line.split(b':')[1])
            if not 0<length<=2000000: raise IOError('JPEG 길이 오류')
            data = raw.read(length)
            if len(data)!=length: raise IOError('수신 중 연결 종료')
            frame = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if frame is None: raise IOError('JPEG 해석 실패')
            yield frame

def run_live(address):
    url = camera_url(address)
    detect(np.zeros((240, 320, 3), np.uint8))
    source = frames(url)
    t = Tracks()
    title = 'MaskLive | click: toggle   SPACE: mask all   Q: exit'
    def click(event,x,y,flags,param):
        if event!=cv2.EVENT_LBUTTONDOWN: return
        hits = [k for k,(a,b,c,d) in t.old.items() if a<=x<c and b<=y<d]
        if len(hits)==1:
            k = hits[0]
            if k in t.visible: t.visible.remove(k)
            elif all(j==k or iou(t.old[k],r)<=.06 for j,r in t.old.items()):
                t.visible.add(k)
    cv2.namedWindow(title)
    cv2.setMouseCallback(title,click)
    last = monotonic()
    try:
        for frame in source:
            view = cv2.resize(frame,(640,round(frame.shape[0]*640/frame.shape[1])))
            boxes = detect(view)
            now = monotonic()
            t.step(boxes, view, now-last>1.2)
            last = now
            cv2.imshow(title,paint(view,t.old,t.visible))
            key = cv2.waitKey(5)&255
            if key==32: t.visible.clear()
            if key in (27,81,113) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1: break
    finally:
        source.close()
        cv2.destroyAllWindows()

if __name__=='__main__':
    run_live(input("ESP32-CAM 주소 > "))
