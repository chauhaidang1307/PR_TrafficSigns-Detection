"""Xử lý nhận diện biển báo dùng chung cho Streamlit và FastAPI."""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

import albumentations as A
import cv2
import numpy as np
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
CONFIG = json.loads((BASE_DIR / "models.json").read_text(encoding="utf-8"))
VI_PATH = BASE_DIR / "class_names_vi.json"
VI_BACKUP_DIR = BASE_DIR / "class_names_vi_backups"
VI_BACKUP_KEEP = 10        # chỉ giữ 10 bản sao lưu gần nhất
VI = json.loads(VI_PATH.read_text(encoding="utf-8"))
IMGSZ = CONFIG["imgsz"]
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
MAX_VIDEO_FRAMES = 600

# Cùng phép biến đổi với lúc train (albumentations.CLAHE áp trực tiếp lên mảng BGR).
CLAHE = A.CLAHE(clip_limit=(CONFIG["clahe"]["clip_limit"],) * 2,
                tile_grid_size=tuple(CONFIG["clahe"]["tile_grid_size"]), p=1.0)

MODELS: dict[str, YOLO] = {}
LOCK = threading.Lock()  # một GPU dùng chung: xử lý tuần tự từng request


def _sync() -> None:
    if DEVICE.startswith("cuda"):
        torch.cuda.synchronize()


def load_model(key: str) -> YOLO:
    path = BASE_DIR / CONFIG["models"][key]["weights"]
    if not path.is_file():
        raise RuntimeError(f"Không tìm thấy weights: {path}")
    return YOLO(str(path))


def _model_for_inference(key: str) -> YOLO:
    # Streamlit chỉ giữ model vừa dùng. FastAPI có thể nạp sẵn nhiều model.
    # Hàm này được gọi trong LOCK để tránh nạp nhiều model đồng thời.
    if key not in MODELS:
        MODELS.clear()
        if DEVICE == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 2))
        MODELS[key] = load_model(key)
    return MODELS[key]


def _resolve(model: Optional[str], clahe: Optional[bool]) -> tuple[str, bool]:
    key = model or CONFIG["default_model"]
    if key not in CONFIG["models"]:
        raise ValueError(f"Model không hợp lệ: '{key}'. Chọn một trong {list(CONFIG['models'])}")
    use_clahe = CONFIG["models"][key]["default_clahe"] if clahe is None else clahe
    return key, use_clahe


def _infer(key: str, img_bgr: np.ndarray, use_clahe: bool, conf: float, iou: float) -> dict:
    """Chạy CLAHE (tuỳ chọn) + YOLO trên một ảnh BGR; trả về detections và thời gian (ms)."""
    model = _model_for_inference(key)
    t0 = time.perf_counter()
    x = CLAHE(image=img_bgr)["image"] if use_clahe else img_bgr
    t1 = time.perf_counter()
    r = model.predict(x, imgsz=IMGSZ, conf=conf, iou=iou, device=DEVICE, verbose=False)[0]
    _sync()
    t2 = time.perf_counter()

    names = model.names
    dets = [
        {
            "class_id": int(c),
            "class_name": names[int(c)],
            "class_name_vi": VI["names"].get(names[int(c)], names[int(c)]),
            "confidence": round(float(s), 4),
            "bbox_xyxy": [round(float(v), 1) for v in box],
        }
        for box, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())
    ]
    clahe_ms, model_ms = (t1 - t0) * 1000, (t2 - t1) * 1000
    total = clahe_ms + model_ms
    return {
        "detections": dets,
        "timing": {
            "clahe_ms": round(clahe_ms, 2),
            "model_ms": round(model_ms, 2),  # tiền xử lý + suy luận + NMS của YOLO
            "total_ms": round(total, 2),
            "fps": round(1000.0 / total, 1) if total > 0 else None,
        },
    }


def health():
    return {
        "status": "ok" if MODELS else "loading",
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if DEVICE.startswith("cuda") else None,
        "models_loaded": list(MODELS),
    }


def model_info(model_keys=None):
    any_model = next(iter(MODELS.values()), None)
    names = list(any_model.names.values()) if any_model else list(VI["names"])
    return {
        "architecture": "YOLOv8s (Ultralytics 8.4.225)",
        "task": "object detection",
        "imgsz": IMGSZ,
        "num_classes": len(names),
        "class_names": names,
        "class_names_vi": VI["names"],
        "class_names_vi_source": VI["_source"],
        "default_model": CONFIG["default_model"],
        "clahe_params": CONFIG["clahe"],
        "metrics_note": CONFIG["metrics_note"],
        "models": {
            k: {f: v[f] for f in ("name", "description", "default_clahe", "metrics")}
            for k, v in CONFIG["models"].items()
            if model_keys is None or k in model_keys
        },
        "timing_note": "fps = 1000 / (clahe_ms + model_ms), đo phía server, không gồm nạp model hoặc giải mã ảnh.",
    }


def update_class_names_vi(names: dict[str, str]):
    with LOCK:
        return _update_class_names_vi(names)


def _update_class_names_vi(names: dict[str, str]):
    global VI
    any_model = next(iter(MODELS.values()), None)
    codes = set(any_model.names.values()) if any_model else set(VI["names"])
    new = {k: v.strip() for k, v in names.items()}
    missing, unknown = sorted(codes - set(new)), sorted(set(new) - codes)
    if missing or unknown:
        raise ValueError(f"Danh sách mã không khớp model. Thiếu: {missing}; không tồn tại: {unknown}")
    bad = [k for k, v in new.items() if not v or len(v) > 150]
    if bad:
        raise ValueError(f"Tên rỗng hoặc dài quá 150 ký tự ở các mã: {bad}")

    changed = {k: {"cu": VI["names"].get(k), "moi": v} for k, v in new.items() if VI["names"].get(k) != v}
    if not changed:
        return {"updated": 0, "changed": {}, "backup": None}
    VI_BACKUP_DIR.mkdir(exist_ok=True)
    backup = VI_BACKUP_DIR / f"class_names_vi_{time.strftime('%Y%m%d_%H%M%S')}.json"
    shutil.copy2(VI_PATH, backup)
    for old in sorted(VI_BACKUP_DIR.glob("class_names_vi_*.json"))[:-VI_BACKUP_KEEP]:
        old.unlink()
    data = {**VI, "names": {k: new[k] for k in VI["names"] if k in new} | new,
            "_updated": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = VI_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, VI_PATH)  # ghi kiểu nguyên tử: không bao giờ để lại file ghi dở
    VI = data
    return {"updated": len(changed), "changed": changed, "backup": backup.name}


def predict_image(data: bytes, *, model=None, clahe=None, conf=0.25, iou=0.7):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    return predict_frame(img, model=model, clahe=clahe, conf=conf, iou=iou)


def predict_frame(img, *, model=None, clahe=None, conf=0.25, iou=0.7):
    key, use_clahe = _resolve(model, clahe)
    if img is None:
        raise ValueError("Không đọc được ảnh. Hãy gửi file JPG hoặc PNG.")
    with LOCK:
        out = _infer(key, img, use_clahe, conf, iou)
    return {
        "model": key,
        "model_name": CONFIG["models"][key]["name"],
        "clahe": use_clahe,
        "image": {"width": img.shape[1], "height": img.shape[0]},
        "num_detections": len(out["detections"]),
        **out,
    }


def predict_video(path, *, model=None, clahe=None, conf=0.25, iou=0.7, frame_stride=1, max_frames=300):
    key, use_clahe = _resolve(model, clahe)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Không đọc được video.")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(src_fps, 2),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
        frames, idx = [], 0
        with LOCK:
            while len(frames) < max_frames:
                ok, img = cap.read()
                if not ok:
                    break
                if idx % frame_stride == 0:
                    out = _infer(key, img, use_clahe, conf, iou)
                    frames.append({
                        "frame_index": idx,
                        "time_s": round(idx / src_fps, 3) if src_fps else None,
                        **out,
                    })
                idx += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError("Video không có frame nào đọc được.")
    tot = [f["timing"]["total_ms"] for f in frames]
    avg = lambda k: round(float(np.mean([f["timing"][k] for f in frames])), 2)
    return {
        "model": key,
        "model_name": CONFIG["models"][key]["name"],
        "clahe": use_clahe,
        "video": info,
        "frame_stride": frame_stride,
        "processed_frames": len(frames),
        "summary": {
            "avg_clahe_ms": avg("clahe_ms"),
            "avg_model_ms": avg("model_ms"),
            "avg_total_ms": avg("total_ms"),
            "avg_fps": round(1000.0 / float(np.mean(tot)), 1),
            "total_detections": sum(len(f["detections"]) for f in frames),
        },
        "frames": frames,
    }
