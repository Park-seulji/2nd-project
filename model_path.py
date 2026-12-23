"""저장 영상 분석에 사용할 YOLO 모델 경로를 찾는다."""
from huggingface_hub import hf_hub_download, try_to_load_from_cache


def yolo_path():
    repo = "deepghs/yolo-face"
    filename = "yolov8n-face/model.onnx"
    cached = try_to_load_from_cache(repo, filename)
    if isinstance(cached, str):
        return cached
    return hf_hub_download(repo, filename)
