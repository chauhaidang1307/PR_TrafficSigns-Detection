"""REST API nhận diện biển báo giao thông Việt Nam (YOLOv8s, 56 lớp).

Chạy:  uvicorn main:app --host 127.0.0.1 --port 8000
Tài liệu API tự sinh: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import albumentations as A
import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
CONFIG = json.loads((BASE_DIR / "models.json").read_text(encoding="utf-8"))
SINGLE_MODEL = os.environ.get("BACKEND_SINGLE_MODEL") == "1"
if SINGLE_MODEL:
    default_key = CONFIG["default_model"]
    CONFIG["models"] = {default_key: CONFIG["models"][default_key]}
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


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Chế độ một model bỏ warm-up để giảm bộ nhớ đỉnh lúc khởi động.
    if SINGLE_MODEL and DEVICE == "cpu":
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
    if not SINGLE_MODEL:
        dummy = np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8)
        for _ in range(3):
            CLAHE(image=dummy)
    for key, m in CONFIG["models"].items():
        path = BASE_DIR / m["weights"]
        if not path.exists():
            raise RuntimeError(f"Không tìm thấy weights: {path}")
        model = YOLO(str(path))
        if not SINGLE_MODEL:
            for _ in range(2):
                model.predict(dummy, imgsz=IMGSZ, device=DEVICE, verbose=False)
        MODELS[key] = model
    yield
    MODELS.clear()


app = FastAPI(
    title="Traffic Sign Detection API",
    description="Nhận diện 56 loại biển báo giao thông Việt Nam bằng YOLOv8s. "
                "Hỗ trợ ảnh và video, chọn model, bật/tắt CLAHE, trả về thời gian xử lý và FPS.",
    version="1.0.0",
    lifespan=lifespan,
)


def _resolve(model: Optional[str], clahe: Optional[bool]) -> tuple[str, bool]:
    key = model or CONFIG["default_model"]
    if key not in MODELS:
        raise HTTPException(400, f"Model không hợp lệ: '{key}'. Chọn một trong {list(MODELS)}")
    use_clahe = CONFIG["models"][key]["default_clahe"] if clahe is None else clahe
    return key, use_clahe


def _infer(key: str, img_bgr: np.ndarray, use_clahe: bool, conf: float, iou: float) -> dict:
    """Chạy CLAHE (tuỳ chọn) + YOLO trên một ảnh BGR; trả về detections và thời gian (ms)."""
    model = MODELS[key]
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


@app.get("/health")
def health():
    return {
        "status": "ok" if MODELS else "loading",
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if DEVICE.startswith("cuda") else None,
        "models_loaded": list(MODELS),
    }


@app.get("/model-info")
def model_info():
    any_model = next(iter(MODELS.values()), None)
    return {
        "architecture": "YOLOv8s (Ultralytics 8.4.225)",
        "task": "object detection",
        "imgsz": IMGSZ,
        "num_classes": len(any_model.names) if any_model else None,
        "class_names": list(any_model.names.values()) if any_model else [],
        "class_names_vi": VI["names"],
        "class_names_vi_source": VI["_source"],
        "default_model": CONFIG["default_model"],
        "clahe_params": CONFIG["clahe"],
        "metrics_note": CONFIG["metrics_note"],
        "models": {
            k: {f: v[f] for f in ("name", "description", "default_clahe", "metrics")}
            for k, v in CONFIG["models"].items()
        },
        "timing_note": "fps = 1000 / (clahe_ms + model_ms), đo phía server, không gồm upload/giải mã ảnh.",
    }


class ClassNamesVI(BaseModel):
    names: dict[str, str] = Field(..., description="Đủ tất cả mã lớp của model -> tên tiếng Việt")


@app.put("/class-names-vi")
def update_class_names_vi(body: ClassNamesVI):
    """Endpoint phụ để quản trị: cập nhật tên tiếng Việt của các lớp biển báo.

    Không đổi model hay mã lớp, chỉ đổi tên hiển thị. Phải gửi đủ tất cả mã lớp; file cũ được
    sao lưu vào class_names_vi_backups/ trước khi ghi. Có hiệu lực ngay, không cần khởi động lại.
    """
    any_model = next(iter(MODELS.values()), None)
    if any_model is None:
        raise HTTPException(503, "Backend đang nạp model, thử lại sau.")
    codes = set(any_model.names.values())
    new = {k: v.strip() for k, v in body.names.items()}
    missing, unknown = sorted(codes - set(new)), sorted(set(new) - codes)
    if missing or unknown:
        raise HTTPException(400, f"Danh sách mã không khớp model. Thiếu: {missing}; không tồn tại: {unknown}")
    bad = [k for k, v in new.items() if not v or len(v) > 150]
    if bad:
        raise HTTPException(400, f"Tên rỗng hoặc dài quá 150 ký tự ở các mã: {bad}")

    changed = {k: {"cu": VI["names"].get(k), "moi": v} for k, v in new.items() if VI["names"].get(k) != v}
    if not changed:
        return {"updated": 0, "changed": {}, "backup": None}
    with LOCK:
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
        VI.clear()
        VI.update(data)
    return {"updated": len(changed), "changed": changed, "backup": backup.name}


@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Ảnh JPG/PNG"),
    model: Optional[str] = Query(None, description="baseline | exp1 | exp2 | exp2_fliplr0 | exp3 (mặc định: exp2)"),
    clahe: Optional[bool] = Query(None, description="Bật/tắt CLAHE; bỏ trống = theo mặc định của model"),
    conf: float = Query(0.25, ge=0.01, le=1.0),
    iou: float = Query(0.7, ge=0.1, le=1.0),
):
    key, use_clahe = _resolve(model, clahe)
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Không đọc được ảnh. Hãy gửi file JPG hoặc PNG.")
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


@app.post("/predict-video")
async def predict_video(
    file: UploadFile = File(..., description="Video MP4/MOV/AVI"),
    model: Optional[str] = Query(None, description="baseline | exp1 | exp2 | exp2_fliplr0 | exp3 (mặc định: exp2)"),
    clahe: Optional[bool] = Query(None, description="Bật/tắt CLAHE; bỏ trống = theo mặc định của model"),
    conf: float = Query(0.25, ge=0.01, le=1.0),
    iou: float = Query(0.7, ge=0.1, le=1.0),
    frame_stride: int = Query(1, ge=1, le=30, description="Xử lý 1 frame mỗi N frame"),
    max_frames: int = Query(300, ge=1, le=MAX_VIDEO_FRAMES, description="Số frame tối đa được xử lý"),
):
    key, use_clahe = _resolve(model, clahe)
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(await file.read())
        cap = cv2.VideoCapture(tmp)
        if not cap.isOpened():
            raise HTTPException(400, "Không đọc được video.")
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
        cap.release()
    finally:
        os.remove(tmp)

    if not frames:
        raise HTTPException(400, "Video không có frame nào đọc được.")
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
