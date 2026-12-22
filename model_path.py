"""저장 영상과 실시간 모드에서 같은 YOLO 모델을 사용한다."""
from huggingface_hub import hf_hub_download, try_to_load_from_cache


def yolo_path():
    repo = "deepghs/yolo-face"
    filename = "yolov8n-face/model.onnx"
    cached = try_to_load_from_cache(repo, filename)
    if isinstance(cached, str):
        return cached
    return hf_hub_download(repo, filename)
