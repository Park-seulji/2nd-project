"""저장 영상 얼굴 모자이크 프로그램."""
from pathlib import Path
from tkinter import messagebox
from traceback import print_exc


def run_file():
    # Windows 파일 선택 창이 다른 DLL을 불러오기 전에 ONNX Runtime을 초기화한다.
    from video_analysis import analyze_faces
    from video_mosaic import process_video
    from selection_ui import select_people, select_video

    source = select_video()
    if source is None:
        return

    people = analyze_faces(source)
    selected_ids = select_people(people)
    output_path = process_video(source, people, selected_ids)
    print("최종 결과 영상:", output_path)
    print("파일 존재 여부:", Path(output_path).exists())


def main():
    try:
        run_file()
    except Exception as exc:
        print_exc()
        messagebox.showerror("영상 처리 오류", str(exc))


if __name__ == "__main__":
    main()
