print("프로그램 시작")

import onnxruntime as ort

print("ONNX Runtime 불러오기 완료")

from huggingface_hub import hf_hub_download
from pathlib import Path
from tqdm.auto import tqdm
import cv2
import numpy as np
from insightface.app import FaceAnalysis
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk


# YOLO 얼굴 검출 모델 불러오기
weights = hf_hub_download(
    "deepghs/yolo-face",
    "yolov8n-face/model.onnx"
)

providers = ["CPUExecutionProvider"]

model = ort.InferenceSession(
    weights,
    providers=providers
)

inp = model.get_inputs()[0]

print(model.get_providers(), inp.shape)


# 얼굴 특징 추출 모델 불러오기
face_app = FaceAnalysis(
    name="buffalo_l",
    providers=providers
)

# CPU 사용
ctx_id = -1

face_app.prepare(
    ctx_id=ctx_id,
    det_size=(640, 640)
)

print("얼굴 특징 추출 모델 준비 완료")


# 영상 분석 설정
MIN_DURATION_SEC = 2
CONF = 0.20


# 얼굴 검출
def detect(frame):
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
    faces = face_app.get(face_img)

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


# 분석된 사람 목록을 화면에 표시하고 모자이크 제외 대상 선택


def select_people(people):

    selected_ids = set()
    check_vars = []

    window = tk.Tk()
    window.title("모자이크 제외 대상 선택")
    window.geometry("750x650")
    window.minsize(600, 450)

    title = tk.Label(
        window,
        text="모자이크에서 제외할 사람을 선택하세요.",
        font=("맑은 고딕", 14, "bold")
    )
    title.pack(pady=10)

    # 사람 목록 영역
    list_container = tk.Frame(window)
    list_container.pack(
        fill="both",
        expand=True,
        padx=10,
        pady=5
    )

    canvas = tk.Canvas(
        list_container,
        highlightthickness=0
    )

    scrollbar = tk.Scrollbar(
        list_container,
        orient="vertical",
        command=canvas.yview
    )

    canvas.configure(
        yscrollcommand=scrollbar.set
    )

    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    # 스크롤할 내부 프레임
    list_frame = tk.Frame(canvas)

    canvas_window = canvas.create_window(
        (0, 0),
        window=list_frame,
        anchor="nw"
    )

    # 내부 목록 크기 변경 시 스크롤 영역 갱신
    def update_scroll(event):
        canvas.configure(
            scrollregion=canvas.bbox("all")
        )

    # 창 너비에 맞춰 목록 너비 조정
    def update_width(event):
        canvas.itemconfigure(
            canvas_window,
            width=event.width
        )

    list_frame.bind(
        "<Configure>",
        update_scroll
    )

    canvas.bind(
        "<Configure>",
        update_width
    )

    # 사람 목록 표시
    for person_id, data in people.items():

        person_frame = tk.Frame(
            list_frame,
            relief="groove",
            borderwidth=1,
            padx=10,
            pady=5
        )

        person_frame.pack(
            fill="x",
            padx=5,
            pady=5
        )

        var = tk.BooleanVar(value=False)
        check_vars.append((person_id, var))

        checkbox = tk.Checkbutton(
            person_frame,
            text=f"사람 {person_id} (약 {data['duration']:.1f}초)",
            variable=var,
            font=("맑은 고딕", 11)
        )

        checkbox.pack(side="left")

        # 대표 얼굴 이미지 표시
        if data.get("best_face") is not None:

            face = cv2.cvtColor(
                data["best_face"],
                cv2.COLOR_BGR2RGB
            )

            face_image = Image.fromarray(face)
            face_image.thumbnail((100, 100))

            photo = ImageTk.PhotoImage(face_image)

            image_label = tk.Label(
                person_frame,
                image=photo
            )

            image_label.image = photo
            image_label.pack(side="right")

    # 목록 생성 후 스크롤 영역 갱신
    window.update_idletasks()

    canvas.configure(
        scrollregion=canvas.bbox("all")
    )

    # 마우스 휠 스크롤
    def mouse_scroll(event):
        canvas.yview_scroll(
            int(-1 * (event.delta / 120)),
            "units"
        )

    canvas.bind_all(
        "<MouseWheel>",
        mouse_scroll
    )

    # 선택 완료
    def finish():

        for person_id, var in check_vars:
            if var.get():
                selected_ids.add(person_id)

        canvas.unbind_all("<MouseWheel>")
        window.destroy()

    # 선택 완료 버튼 고정
    button_frame = tk.Frame(window)
    button_frame.pack(
        fill="x",
        pady=10
    )

    button = tk.Button(
        button_frame,
        text="선택 완료",
        command=finish,
        font=("맑은 고딕", 12),
        padx=20,
        pady=5
    )

    button.pack()

    window.mainloop()

    print("모자이크 제외 대상:", sorted(selected_ids))

    return selected_ids


# 영상 파일 선택
root = tk.Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    title="분석할 영상 선택",
    filetypes=[
        ("Video files", "*.mp4 *.avi *.mov *.mkv")
    ]
)

root.destroy()

assert file_path, "영상을 선택하지 않았습니다."

source = Path(file_path).resolve()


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



# 1. 동영상 얼굴 분석
people = analyze_faces(source)

# 2. 모자이크 제외 대상 선택
selected_ids = select_people(people)

# 3. 모자이크 처리
output_path = process_video(
    source,
    people,
    selected_ids
)

# 4. 결과 확인
print("최종 결과 영상:", output_path)
print("파일 존재 여부:", Path(output_path).exists())
