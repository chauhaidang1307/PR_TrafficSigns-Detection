"""Hàm vẽ kết quả nhận diện dùng chung cho app Streamlit (app.py) và cửa sổ live (screen_live.py).
Chỉ vẽ lại kết quả JSON nhận từ backend, không chạy model."""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "DejaVuSans.ttf")

# Màu khung theo ĐỘ TIN CẬY của model (RGB). Không có nhãn thật nên app KHÔNG biết dự đoán
# đúng hay sai; màu chỉ cho biết model chắc chắn đến mức nào.
CONF_LEVELS = [(0.5, (0, 200, 0), "≥ 50%: tin cậy cao"),
               (0.25, (255, 170, 0), "25–50%: cần kiểm tra"),
               (0.0, (230, 40, 40), "< 25%: không chắc chắn")]


def conf_color(c):
    return next(col for thr, col, _ in CONF_LEVELS if c >= thr)


def legend_md():
    names = {(0, 200, 0): "🟩", (255, 170, 0): "🟧", (230, 40, 40): "🟥"}
    return " · ".join(f"{names[col]} {txt}" for _, col, txt in CONF_LEVELS) + \
        " — màu thể hiện độ tin cậy của model, không phải đúng/sai."


def draw(img_bgr, detections, vi_names=False):
    """Vẽ box (màu theo độ tin cậy) và nhãn. vi_names=True: ghi tên biển tiếng Việt thay cho mã."""
    img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(img)
    W, H = img.size
    th = max(2, round(min(W, H) / 300))
    font = ImageFont.truetype(FONT_PATH, max(12, round(min(W, H) / (40 if vi_names else 45))))
    for d in detections:
        dr.rectangle(d["bbox_xyxy"], outline=conf_color(d["confidence"]), width=th)
    placed = []  # các ô nhãn đã vẽ, để nhãn sau không đè lên nhãn trước
    for d in sorted(detections, key=lambda d: -d["confidence"]):
        x1, y1, x2, y2 = d["bbox_xyxy"]
        col = conf_color(d["confidence"])
        name = d["class_name_vi"] if vi_names else d["class_name"]
        label = f'{name} {d["confidence"]:.0%}'
        l, t, r, b = dr.textbbox((0, 0), label, font=font)
        bw, bh = r - l + 6, b - t + 6
        lx = min(max(0, x1), max(0, W - bw))   # giữ nhãn trong khung hình
        ly = y1 - bh                            # mặc định đặt ngay trên box
        overlap = lambda y: any(lx < px2 and lx + bw > px1 and y < py2 and y + bh > py1
                                for px1, py1, px2, py2 in placed)
        while ly >= 0 and overlap(ly):          # đẩy lên trên cho tới khi không đè
            ly -= bh + 2
        if ly < 0:                              # hết chỗ phía trên: xếp xuống dưới box
            ly = y2 + 2
            while ly + bh <= H and overlap(ly):
                ly += bh + 2
        placed.append((lx, ly, lx + bw, ly + bh))
        dr.rectangle([lx, ly, lx + bw, ly + bh], fill=col)
        dr.text((lx + 3 - l, ly + 3 - t), label, font=font, fill=(0, 0, 0))
    return np.asarray(img)
