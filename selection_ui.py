"""영상 파일 및 모자이크 제외 대상 선택 화면."""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, simpledialog

import cv2
from PIL import Image, ImageTk


def select_mode(previous_address=""):
    root = tk.Tk()
    root.title("얼굴 모자이크")
    root.resizable(False, False)
    selection = None

    def choose(mode):
        nonlocal selection
        address = previous_address
        if mode == "live":
            address = simpledialog.askstring(
                "실시간 카메라", "ESP32-CAM 주소 (예: http://192.168.0.10/)",
                initialvalue=previous_address, parent=root,
            )
            if address is None:
                return
        selection = mode, address
        root.destroy()

    tk.Label(root, text="영상 선택", font=("맑은 고딕", 15, "bold")).pack(pady=16)
    for label, mode in [("저장된 동영상", "file"), ("실시간 카메라", "live")]:
        tk.Button(root, text=label, command=lambda m=mode: choose(m),
                  width=28, height=2).pack(padx=28, pady=5)
    tk.Button(root, text="종료", command=root.destroy).pack(pady=16)
    root.mainloop()
    return selection


def select_video():
    root = tk.Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename(
        title="분석할 영상 선택",
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mov *.mkv")
        ]
    )

    root.destroy()
    return Path(file_path).resolve() if file_path else None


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
