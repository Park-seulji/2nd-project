"""로컬 웹에서 영상 분석, 인물 선택, 모자이크 저장을 진행한다."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

from flask import Flask, abort, redirect, render_template, request, send_file, url_for

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = Path(__file__).resolve().parent / "uploads"
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
# 모델과 CPU를 여러 요청이 동시에 점유하지 않도록 순차 처리한다.
worker = ThreadPoolExecutor(max_workers=1)
lock = Lock()


@dataclass
class Job:
    source: Path
    name: str
    state: str = "queued"
    progress: int = 0
    people: dict = field(default_factory=dict)
    output: Path | None = None
    error: str = ""
    updated: float = field(default_factory=monotonic)

    def report(self, current, total):
        if total > 0:
            self.progress = min(99, int(current * 100 / total))


jobs = {}


def execute(job, selected=None):
    try:
        if selected is None:
            job.state = "analyzing"
            from video_analysis import analyze_faces
            job.people = analyze_faces(job.source, on_progress=job.report)
            job.state = "select"
        else:
            job.state = "processing"
            from video_mosaic import process_video
            job.output = Path(process_video(job.source, job.people, selected, on_progress=job.report))
            job.people = {}
            job.state = "done"
    except Exception as exc:
        app.logger.exception("영상 처리 실패")
        job.error = str(exc) if isinstance(exc, ValueError) else "영상을 처리할 수 없습니다. 터미널에서 오류를 확인하세요."
        job.people = {}
        job.state = "error"
    finally:
        job.updated = monotonic()


@app.after_request
def private_response(response):
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html", job=None)
    file = request.files.get("video")
    if not file or not file.filename:
        return render_template("index.html", job=None, error="영상을 선택하세요."), 400
    name = Path(file.filename).name
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return render_template("index.html", job=None, error="MP4, AVI, MOV, MKV 파일을 선택하세요."), 400

    token = uuid4().hex
    folder = Path(app.config["UPLOAD_FOLDER"])
    folder.mkdir(exist_ok=True, parents=True)
    job = Job(folder / (token + suffix), name)
    file.save(job.source)
    with lock:
        # 오래 방치된 선택 화면의 얼굴 특징을 메모리에서 정리한다.
        for key, old in list(jobs.items()):
            if old.state in {"done", "select", "error"} and monotonic() - old.updated > 86400:
                del jobs[key]
        jobs[token] = job
        worker.submit(execute, job)
    return redirect(url_for("task", token=token), code=303)


def lookup(token):
    job = jobs.get(token)
    if job is None:
        abort(404, "작업이 만료되었습니다. 시작 화면에서 영상을 다시 선택하세요.")
    return job


@app.route("/tasks/<token>", methods=["GET", "POST"])
def task(token):
    job = lookup(token)
    if request.method == "POST":
        with lock:
            if job.state == "select":
                try:
                    selected = {int(value) for value in request.form.getlist("person")}
                except ValueError:
                    abort(400)
                if not selected.issubset(job.people):
                    abort(400)
                job.progress = 0
                job.state = "queued"
                worker.submit(execute, job, selected)
        return redirect(url_for("task", token=token), code=303)
    return render_template("index.html", job=job, state=job.state, token=token)


@app.get("/tasks/<token>/status")
def status(token):
    job = lookup(token)
    return {"state": job.state, "progress": job.progress}


@app.get("/tasks/<token>/face/<int:pid>")
def portrait(token, pid):
    import cv2
    person = lookup(token).people.get(pid)
    if person is None or person.get("best_face") is None:
        abort(404)
    ok, data = cv2.imencode(".jpg", person["best_face"])
    if not ok:
        abort(500)
    return app.response_class(data.tobytes(), mimetype="image/jpeg")


@app.get("/tasks/<token>/download")
def download(token):
    job = lookup(token)
    if job.state != "done" or not job.output or not job.output.is_file():
        abort(404)
    return send_file(job.output, as_attachment=True,
                     download_name=Path(job.name).stem + "_mosaic_result.mp4")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
