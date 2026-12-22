"""저장 영상 및 실시간 카메라 얼굴 모자이크 프로그램."""
from pathlib import Path
from tkinter import messagebox
from traceback import print_exc

from selection_ui import select_mode, select_people, select_video


def run_file():
    source = select_video()
    if source is None:
        return

    from video_analysis import analyze_faces
    from video_mosaic import process_video

    people = analyze_faces(source)
    selected_ids = select_people(people)
    output_path = process_video(source, people, selected_ids)
    print("최종 결과 영상:", output_path)
    print("파일 존재 여부:", Path(output_path).exists())


def main():
    address = ""
    while True:
        selection = select_mode(address)
        if selection is None:
            return
        mode, address = selection
        try:
            if mode == "live":
                from live_mosaic import run_live
                run_live(address)
            else:
                run_file()
        except Exception as exc:
            print_exc()
            messagebox.showerror("영상 처리 오류", str(exc))


if __name__ == "__main__":
    main()
