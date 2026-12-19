"""REST API nhận diện biển báo giao thông Việt Nam (YOLOv8s, 56 lớp).

Chạy:  uvicorn main:app --host 127.0.0.1 --port 8000
Tài liệu API tự sinh: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

import backend

CONFIG = backend.CONFIG
SINGLE_MODEL = os.environ.get("BACKEND_SINGLE_MODEL") == "1"
MODEL_KEYS = (CONFIG["default_model"],) if SINGLE_MODEL else tuple(CONFIG["models"])
MAX_VIDEO_FRAMES = backend.MAX_VIDEO_FRAMES


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Chế độ một model bỏ warm-up để giảm bộ nhớ đỉnh lúc khởi động.
    if SINGLE_MODEL and backend.DEVICE == "cpu":
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
    if not SINGLE_MODEL:
        dummy = np.zeros((backend.IMGSZ, backend.IMGSZ, 3), dtype=np.uint8)
        for _ in range(3):
            backend.CLAHE(image=dummy)
    for key in MODEL_KEYS:
        model = backend.load_model(key)
        if not SINGLE_MODEL:
            for _ in range(2):
                model.predict(dummy, imgsz=backend.IMGSZ, device=backend.DEVICE, verbose=False)
        backend.MODELS[key] = model
    yield
    backend.MODELS.clear()


app = FastAPI(
    title="Traffic Sign Detection API",
    description="Nhận diện 56 loại biển báo giao thông Việt Nam bằng YOLOv8s. "
                "Hỗ trợ ảnh và video, chọn model, bật/tắt CLAHE, trả về thời gian xử lý và FPS.",
    version="1.0.0",
    lifespan=lifespan,
)


def _check_model(model):
    if model is not None and model not in MODEL_KEYS:
        raise HTTPException(400, f"Model không hợp lệ: '{model}'. Chọn một trong {list(MODEL_KEYS)}")


@app.get("/health")
def health():
    return backend.health()


@app.get("/model-info")
def model_info():
    return backend.model_info(MODEL_KEYS)


class ClassNamesVI(BaseModel):
    names: dict[str, str] = Field(..., description="Đủ tất cả mã lớp của model -> tên tiếng Việt")


@app.put("/class-names-vi")
def update_class_names_vi(body: ClassNamesVI):
    """Endpoint phụ để quản trị: cập nhật tên tiếng Việt của các lớp biển báo.

    Không đổi model hay mã lớp, chỉ đổi tên hiển thị. Phải gửi đủ tất cả mã lớp; file cũ được
    sao lưu vào class_names_vi_backups/ trước khi ghi. Có hiệu lực ngay, không cần khởi động lại.
    """
    if not backend.MODELS:
        raise HTTPException(503, "Backend đang nạp model, thử lại sau.")
    try:
        return backend.update_class_names_vi(body.names)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Ảnh JPG/PNG"),
    model: Optional[str] = Query(None, description="baseline | exp1 | exp2 | exp2_fliplr0 | exp3 (mặc định: exp2)"),
    clahe: Optional[bool] = Query(None, description="Bật/tắt CLAHE; bỏ trống = theo mặc định của model"),
    conf: float = Query(0.25, ge=0.01, le=1.0),
    iou: float = Query(0.7, ge=0.1, le=1.0),
):
    _check_model(model)
    try:
        return await run_in_threadpool(backend.predict_image, await file.read(),
                                       model=model, clahe=clahe, conf=conf, iou=iou)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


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
    _check_model(model)
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"video{suffix}"
        with path.open("wb") as dst:
            await run_in_threadpool(shutil.copyfileobj, file.file, dst)
        try:
            return await run_in_threadpool(backend.predict_video, path, model=model, clahe=clahe,
                                           conf=conf, iou=iou, frame_stride=frame_stride, max_frames=max_frames)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
