"""영상 파일 및 모자이크 제외 대상 선택 화면."""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import cv2
from PIL import Image, ImageDraw, ImageOps, ImageTk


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


BG = "#F5F6FA"
INK = "#20263B"
MUTED = "#626B80"
ACCENT = "#5644D8"
FONT = "맑은 고딕"


def _rounded(canvas, x, y, right, bottom, radius, **style):
    r = radius
    return canvas.create_polygon(
        x+r, y, right-r, y, right, y, right, y+r,
        right, bottom-r, right, bottom, right-r, bottom,
        x+r, bottom, x, bottom, x, bottom-r, x, y+r, x, y,
        smooth=True, splinesteps=24, **style
    )


def _portrait(face):
    image = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
    image = ImageOps.fit(image, (64, 64), method=Image.Resampling.LANCZOS)
    mask = Image.new("L", (256, 256))
    ImageDraw.Draw(mask).ellipse((0, 0, 255, 255), fill=255)
    image.putalpha(mask.resize(image.size, Image.Resampling.LANCZOS))
    return ImageTk.PhotoImage(image)


def select_people(people):
    window = tk.Tk()
    window.title("모자이크 제외 대상 선택")
    window.configure(bg=BG)
    window.geometry("660x620")
    window.minsize(480, 380)
    selected = set()
    result = set()

    header = tk.Frame(window, bg=BG)
    header.pack(fill="x", padx=30, pady=(24, 18))
    tk.Label(header, text="모자이크 제외 대상", font=(FONT, 18, "bold"),
             bg=BG, fg=INK).pack(anchor="w")
    tk.Label(header, text="얼굴을 가리지 않을 사람을 선택하세요. 선택하지 않은 사람은 모자이크 처리됩니다.",
             font=(FONT, 10), bg=BG, fg=MUTED, justify="left", wraplength=410).pack(anchor="w", pady=(6, 0))

    footer = tk.Frame(window, bg="white")
    footer.pack(side="bottom", fill="x")
    count = tk.Label(footer, font=(FONT, 11, "bold"), fg=ACCENT, bg="white")
    count.pack(side="left", padx=28)

    def finish(event=None):
        result.update(selected)
        window.destroy()

    action = tk.Canvas(footer, width=158, height=48, bg="white",
                       highlightthickness=0, cursor="hand2", takefocus=True)
    action.pack(side="right", padx=26, pady=16)
    button = _rounded(action, 1, 1, 157, 47, 17, fill=ACCENT)
    action.create_text(79, 24, text="선택 완료", fill="white", font=(FONT, 11, "bold"))
    action.bind("<Button-1>", finish)
    action.bind("<space>", finish)
    action.bind("<Return>", finish)
    action.bind("<Enter>", lambda e: action.itemconfigure(button, fill="#4433BD"))
    action.bind("<Leave>", lambda e: action.itemconfigure(button, fill=ACCENT))
    action.bind("<FocusIn>", lambda e: action.itemconfigure(button, outline=INK, width=2))
    action.bind("<FocusOut>", lambda e: action.itemconfigure(button, outline=""))

    area = tk.Frame(window, bg=BG)
    area.pack(fill="both", expand=True, padx=(26, 12), pady=(0, 14))
    canvas = tk.Canvas(area, bg=BG, highlightthickness=0, yscrollincrement=12)
    bar = tk.Scrollbar(area, command=canvas.yview, width=12)
    canvas.pack(side="left", fill="both", expand=True)

    def scroll_state(first, last):
        if float(last) - float(first) < 1:
            bar.pack(side="right", fill="y")
        else:
            bar.pack_forget()
        bar.set(first, last)

    canvas.configure(yscrollcommand=scroll_state)
    rows = tk.Frame(canvas, bg=BG)
    container = canvas.create_window(0, 0, window=rows, anchor="nw")
    rows.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(container, width=e.width))

    def scroll(event):
        if rows.winfo_height() > canvas.winfo_height():
            canvas.yview_scroll(-int(event.delta / 120) * 4, "units")

    window.bind("<MouseWheel>", scroll)

    def update_count():
        count.configure(text=f"전체 {len(people)}명 중 {len(selected)}명 선택")

    def add_person(person_id, data):
        row = tk.Canvas(rows, height=92, bg=BG, highlightthickness=0,
                        cursor="hand2", takefocus=True)
        row.pack(fill="x", pady=(0, 10))
        face = data.get("best_face")
        photo = _portrait(face) if face is not None and face.size else None

        def draw(event=None):
            w = row.winfo_width()
            checked = person_id in selected
            focused = window.focus_get() == row
            hover = row.winfo_containing(*row.winfo_pointerxy()) == row
            row.delete("all")
            _rounded(row, 2, 2, w-2, 90, 20, fill="#EFEDFF" if checked else "white",
                     outline=ACCENT if checked or focused else "#BBB5F6" if hover else "#E6E8F0",
                     width=2 if checked or focused else 1)
            if photo:
                row.create_image(52, 46, image=photo)
            else:
                row.create_oval(20, 14, 84, 78, fill="#E6E5FA", outline="")
                row.create_text(52, 46, text=str(person_id), font=(FONT, 15, "bold"), fill=ACCENT)
            row.create_text(104, 32, text=f"인물 {person_id}", anchor="w",
                            fill=INK, font=(FONT, 12, "bold"))
            row.create_text(104, 60, text=f"등장 시간  약 {data['duration']:.1f}초",
                            anchor="w", fill=MUTED, font=(FONT, 10))
            x = w - 40
            row.create_oval(x-13, 33, x+13, 59, fill=ACCENT if checked else "white",
                            outline=ACCENT if checked else "#B8BED1", width=2)
            if checked:
                row.create_line(x-6, 46, x-2, 50, x+6, 41, fill="white", width=3,
                                capstyle="round", joinstyle="round")

        def toggle(event):
            row.focus_set()
            selected.symmetric_difference_update({person_id})
            update_count()
            draw()

        def focus(event):
            top = row.winfo_y()
            bottom = top + row.winfo_height()
            if top < canvas.canvasy(0):
                canvas.yview_moveto(top / rows.winfo_height())
            elif bottom > canvas.canvasy(canvas.winfo_height()):
                canvas.yview_moveto((bottom - canvas.winfo_height() + 8) / rows.winfo_height())
            draw()

        for sequence in ("<Configure>", "<Enter>", "<Leave>", "<FocusOut>"):
            row.bind(sequence, draw)
        row.bind("<FocusIn>", focus)
        row.bind("<Button-1>", toggle)
        row.bind("<space>", toggle)
        row.bind("<Return>", toggle)

    for person_id, data in people.items():
        add_person(person_id, data)
    if not people:
        tk.Label(rows, text="선택할 인물이 없습니다.", bg=BG, fg=MUTED,
                 font=(FONT, 12)).pack(pady=50)

    update_count()
    window.mainloop()
    print("모자이크 제외 대상:", sorted(result))
    return result
