
"""Flask 웹 애플리케이션."""
from pathlib import Path
from uuid import uuid4

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.route("/", methods=["GET", "POST"])
def index():
    uploaded_filename = None
    error = None

    if request.method == "POST":
        file = request.files.get("video")

        if file is None or file.filename == "":
            error = "동영상 파일을 선택해 주세요."

        elif not allowed_file(file.filename):
            error = "MP4, AVI, MOV, MKV 파일만 업로드할 수 있습니다."

        else:
            filename = secure_filename(file.filename)
            save_name = f"{uuid4().hex}_{filename}"
            save_path = UPLOAD_FOLDER / save_name
            file.save(save_path)

            uploaded_filename = filename

    return render_template(
        "index.html",
        uploaded_filename=uploaded_filename,
        error=error
    )


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )