"""Nhận diện biển báo LIVE, vẽ kết quả THẲNG LÊN MÀN HÌNH (lớp phủ trong suốt) - chỉ Windows.

- Chụp liên tục vùng màn hình đã chọn -> nhận diện từng khung trên máy hoặc qua API.
  Client không nạp model.
- Kết quả (khung + tên biển tiếng Việt + độ tin cậy) được vẽ lên một lớp phủ trong suốt,
  luôn nằm trên cùng, chuột bấm xuyên qua được, đặt đúng vị trí của vùng video.
- Lớp phủ được loại khỏi ảnh chụp màn hình (SetWindowDisplayAffinity), nên model không
  "nhìn thấy" các khung do chính nó vẽ.
- Khi bật --show-in-capture (để Discord/OBS thấy lớp phủ), ảnh chụp sẽ dính khung/nhãn vừa vẽ.
  Vùng bị lớp phủ che được thay bằng điểm ảnh của khung trước đó (chưa bị che) trước khi gửi
  cho model; nếu không, nhãn che mất biển -> model mất biển -> nhãn biến mất -> thấy lại biển,
  và box chớp liên tục.
- Mỗi vòng lặp luôn lấy khung hình MỚI NHẤT; khung cũ bị bỏ qua khi xử lý chậm hơn video.

Chạy (thường được mở từ app Streamlit):
    python screen_live.py --model exp2 --conf 0.25
Thoát: Ctrl+Shift+Q (ở bất kỳ cửa sổ nào) hoặc nút "Dừng" trên app.
Livestream (Discord/OBS): thêm --show-in-capture và chia sẻ TOÀN MÀN HÌNH (không phải một cửa sổ).
"""
import argparse
import ctypes
import sys
from pathlib import Path
import threading
import time
import tkinter as tk

import cv2
import mss
import numpy as np
import requests

from tracker import Tracker
from viz import conf_color

SELECT_WIN = "Keo chuot chon vung video, Enter de bat dau (Enter ngay = ca man hinh)"
MAX_SEND_WIDTH = 1280      # thu nhỏ khung quá lớn trước khi gửi để giảm thời gian truyền
TRANSPARENT = "#ff00ff"    # màu được Windows coi là trong suốt trên lớp phủ
FONT = ("Segoe UI", 12, "bold")
OVERLAY_PAD = 4            # nới vùng lớp phủ (pixel) khi thay điểm ảnh, vì nét vẽ dày 3 px
user32 = ctypes.windll.user32

# Toạ độ màn hình tính theo pixel thật (khớp với mss) kể cả khi Windows đang scale 125%/150%.
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    user32.SetProcessDPIAware()


def select_region(sct, monitor_idx):
    """Chụp màn hình và cho người dùng kéo chọn vùng; trả về dict mss {left, top, width, height}."""
    mon = sct.monitors[monitor_idx]
    shot = cv2.cvtColor(np.asarray(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
    scale = min(1.0, 1280 / shot.shape[1], 720 / shot.shape[0])
    preview = cv2.resize(shot, None, fx=scale, fy=scale) if scale < 1 else shot
    cv2.namedWindow(SELECT_WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowProperty(SELECT_WIN, cv2.WND_PROP_TOPMOST, 1)
    x, y, w, h = cv2.selectROI(SELECT_WIN, preview, showCrosshair=False)
    cv2.destroyWindow(SELECT_WIN)
    if w == 0 or h == 0:
        return {k: mon[k] for k in ("left", "top", "width", "height")}
    return {"left": mon["left"] + int(x / scale), "top": mon["top"] + int(y / scale),
            "width": int(w / scale), "height": int(h / scale)}


class Detector(threading.Thread):
    """Luồng nền: chụp vùng màn hình -> nhận diện -> lưu kết quả mới nhất (toạ độ màn hình)."""

    def __init__(self, region, backend, params, track=True, restore_overlay=False):
        super().__init__(daemon=True)
        self.region, self.backend, self.params = region, backend, params
        # restore_overlay: lớp phủ có trong ảnh chụp -> thay vùng đó bằng điểm ảnh của khung trước
        self.restore_overlay = restore_overlay
        self.drawn = []            # các hình lớp phủ đang vẽ (toạ độ trong vùng chụp), Overlay cập nhật
        self.clean = None          # khung gần nhất đã được thay vùng lớp phủ
        self.tracker = Tracker() if track else None  # làm mượt box giữa các khung
        self.lock = threading.Lock()
        self.result = {"dets": [], "status": "Đang khởi tạo nhận diện...", "fps": 0.0}
        self.stop = False
        self.counts = []  # số biển mỗi khung, để in tổng kết khi thoát

    def _remove_overlay(self, frame, shapes):
        """Thay các điểm ảnh bị lớp phủ che bằng điểm ảnh tương ứng của khung trước đó."""
        if self.clean is None or self.clean.shape != frame.shape or not shapes:
            self.clean = frame.copy()
            return frame
        mask = np.zeros(frame.shape[:2], np.uint8)
        p = OVERLAY_PAD
        for kind, (x1, y1, x2, y2) in shapes:
            a, b, c, d = int(x1) - p, int(y1) - p, int(x2) + p, int(y2) + p
            if kind == "box":     # chỉ phần viền
                cv2.rectangle(mask, (a, b), (c, d), 1, 3 + 2 * p)
            else:                 # nhãn, thanh trạng thái: cả hình chữ nhật
                cv2.rectangle(mask, (a, b), (c, d), 1, -1)
        m = mask.astype(bool)
        frame[m] = self.clean[m]
        self.clean = frame.copy()
        return frame

    def run(self):
        if self.backend is None:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Project_1_Backend"))
            from backend import predict_frame
        else:
            http = requests.Session()
        fps_ema, t_prev, t_log = None, time.perf_counter(), time.perf_counter()
        with getattr(mss, "MSS", mss.mss)() as sct:
            while not self.stop:
                with self.lock:
                    before = list(self.drawn)
                frame = cv2.cvtColor(np.asarray(sct.grab(self.region)), cv2.COLOR_BGRA2BGR)
                if self.restore_overlay:
                    with self.lock:
                        after = list(self.drawn)  # lớp phủ có thể vừa vẽ lại trong lúc chụp
                    frame = self._remove_overlay(frame, before + after)
                s = min(1.0, MAX_SEND_WIDTH / frame.shape[1])
                if s < 1:
                    frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                try:
                    if self.backend is None:
                        res = predict_frame(frame, **self.params)
                    else:
                        _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        r = http.post(f"{self.backend}/predict", params=self.params, timeout=10,
                                      files={"file": ("frame.jpg", jpg.tobytes(), "image/jpeg")})
                        r.raise_for_status()
                        res = r.json()
                    raw = res["detections"]
                    shown = self.tracker.update(raw) if self.tracker else raw
                    # đổi toạ độ ảnh gửi đi -> toạ độ trên màn hình
                    dets = [{**d, "screen_xyxy": [self.region["left"] + d["bbox_xyxy"][0] / s,
                                                  self.region["top"] + d["bbox_xyxy"][1] / s,
                                                  self.region["left"] + d["bbox_xyxy"][2] / s,
                                                  self.region["top"] + d["bbox_xyxy"][3] / s]}
                            for d in shown]
                    status = (f'{res["model_name"]} · CLAHE {"bật" if res["clahe"] else "tắt"} · '
                              f'server {res["timing"]["total_ms"]:.0f} ms')
                except Exception as e:  # backend tắt/lỗi: không vẽ khung, báo lỗi ở góc
                    dets, raw, status = [], [], f"Lỗi nhận diện: {type(e).__name__}"
                    time.sleep(0.5)
                now = time.perf_counter()
                fps = 1.0 / max(now - t_prev, 1e-6)
                t_prev = now
                fps_ema = fps if fps_ema is None else 0.9 * fps_ema + 0.1 * fps
                self.counts.append(len(raw))  # số biển model thấy (trước tracking)
                with self.lock:
                    self.result = {"dets": dets, "status": status, "fps": fps_ema}
                if now - t_log > 2:
                    t_log = now
                    print(f"FPS live: {fps_ema:.1f} | so bien: {len(dets)}", flush=True)


class Overlay:
    """Lớp phủ trong suốt phủ đúng vùng video, vẽ lại kết quả mới nhất ~30 lần/giây."""

    def __init__(self, region, detector, exclude_from_capture=True, duration=None):
        self.region, self.det = region, detector
        self.t_end = time.time() + duration if duration else None
        self.root = tk.Tk()
        self.root.overrideredirect(True)                 # không viền, không thanh tiêu đề
        self.root.attributes("-topmost", True)
        self.root.attributes("-transparentcolor", TRANSPARENT)
        self.root.geometry(f'{region["width"]}x{region["height"]}+{region["left"]}+{region["top"]}')
        self.cv = tk.Canvas(self.root, bg=TRANSPARENT, highlightthickness=0,
                            width=region["width"], height=region["height"])
        self.cv.pack()
        self.last_sig = None       # chỉ vẽ lại khi kết quả đổi, tránh nháy do xoá/vẽ lại liên tục
        self.status_items = None
        self.root.update_idletasks()
        hwnd = user32.GetParent(self.root.winfo_id())
        # Chuột bấm xuyên qua lớp phủ (WS_EX_LAYERED | WS_EX_TRANSPARENT), ẩn khỏi taskbar.
        GWL_EXSTYLE, WS_EX_LAYERED, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW = -20, 0x80000, 0x20, 0x80
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW)
        # Loại lớp phủ khỏi ảnh chụp màn hình (Windows 10 2004+), để không tự nhận diện chính nó.
        # Hệ quả: phần mềm chia sẻ màn hình (Discord, OBS...) cũng không thấy lớp phủ;
        # dùng --show-in-capture khi cần livestream.
        if exclude_from_capture and not user32.SetWindowDisplayAffinity(hwnd, 0x11):
            print("Canh bao: khong loai duoc lop phu khoi anh chup man hinh", flush=True)
        self.tick()

    def tick(self):
        # Ctrl+Shift+Q để thoát (đọc phím toàn cục vì lớp phủ không nhận focus).
        hotkey = all(user32.GetAsyncKeyState(k) & 0x8000 for k in (0x11, 0x10, 0x51))
        if hotkey or (self.t_end and time.time() > self.t_end):
            self.det.stop = True
            self.root.destroy()
            return
        with self.det.lock:
            res = dict(self.det.result)
        cv, L, T = self.cv, self.region["left"], self.region["top"]
        status = f'{res["status"]} · {res["fps"]:.0f} FPS · Ctrl+Shift+Q: thoát'
        sig = tuple((d["class_name_vi"], f'{d["confidence"]:.0%}', *(round(v) for v in d["screen_xyxy"]))
                    for d in res["dets"])
        if sig == self.last_sig:      # kết quả không đổi: giữ nguyên hình, chỉ cập nhật chữ trạng thái
            cv.itemconfigure(self.status_items[0], text=status)
            self._fit_status()
            self.root.after(33, self.tick)
            return
        self.last_sig = sig
        cv.delete("all")
        placed, drawn = [], []
        for d in sorted(res["dets"], key=lambda d: -d["confidence"]):
            x1, y1, x2, y2 = (d["screen_xyxy"][0] - L, d["screen_xyxy"][1] - T,
                              d["screen_xyxy"][2] - L, d["screen_xyxy"][3] - T)
            col = "#%02x%02x%02x" % conf_color(d["confidence"])
            cv.create_rectangle(x1, y1, x2, y2, outline=col, width=3)
            drawn.append(("box", (x1, y1, x2, y2)))
            txt = cv.create_text(0, 0, text=f'{d["class_name_vi"]} {d["confidence"]:.0%}',
                                 font=FONT, fill="black", anchor="nw")
            bx1, by1, bx2, by2 = cv.bbox(txt)
            bw, bh = bx2 - bx1 + 6, by2 - by1 + 2
            lx = min(max(0, x1), max(0, self.region["width"] - bw))
            ly = y1 - bh
            hit = lambda y: any(lx < p[2] and lx + bw > p[0] and y < p[3] and y + bh > p[1] for p in placed)
            while ly >= 0 and hit(ly):
                ly -= bh + 2
            if ly < 0:
                ly = y2 + 2
                while ly + bh <= self.region["height"] and hit(ly):
                    ly += bh + 2
            placed.append((lx, ly, lx + bw, ly + bh))
            drawn.append(("label", (lx, ly, lx + bw, ly + bh)))
            bg = cv.create_rectangle(lx, ly, lx + bw, ly + bh, fill=col, outline=col)
            cv.coords(txt, lx + 3, ly + 1)
            cv.tag_raise(txt, bg)
        st = cv.create_text(8, 8, text=status, font=("Segoe UI", 10), fill="white", anchor="nw")
        sbg = cv.create_rectangle(0, 0, 0, 0, fill="#202020", outline="")
        cv.tag_raise(st, sbg)
        self.status_items = (st, sbg)
        self._fit_status()
        # thanh trạng thái: chữ có thể dài thêm chút khi số liệu đổi, nên nới thêm 60 px
        sx1, sy1, sx2, sy2 = cv.bbox(st)
        drawn.append(("label", (0, 0, sx2 + 60, sy2 + 4)))
        with self.det.lock:
            self.det.drawn = drawn
        self.root.after(33, self.tick)

    def _fit_status(self):
        st, sbg = self.status_items
        sx1, sy1, sx2, sy2 = self.cv.bbox(st)
        self.cv.coords(sbg, sx1 - 4, sy1 - 2, sx2 + 4, sy2 + 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="chạy model trên máy")
    ap.add_argument("--backend", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None, help="baseline | exp1 | exp2 | exp2_fliplr0 | exp3")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--clahe", choices=["true", "false"], default=None)
    ap.add_argument("--monitor", type=int, default=1, help="1 = màn hình chính")
    ap.add_argument("--region", default=None,
                    help="left,top,width,height (pixel); bỏ trống = kéo chuột chọn vùng")
    ap.add_argument("--show-in-capture", action="store_true",
                    help="cho lớp phủ hiện khi chia sẻ màn hình (Discord/OBS); vùng lớp phủ trong ảnh chụp "
                         "được thay bằng điểm ảnh của khung trước trước khi gửi cho model")
    ap.add_argument("--no-track", action="store_true", help="tắt tracking (vẽ đúng kết quả từng khung)")
    ap.add_argument("--duration", type=float, default=None, help="tự thoát sau N giây (để kiểm thử)")
    args = ap.parse_args()

    params = {"conf": args.conf}
    if args.model:
        params["model"] = args.model
    if args.clahe:
        params["clahe"] = args.clahe == "true" if args.local else args.clahe

    if args.region:
        l, t, w, h = map(int, args.region.split(","))
        region = {"left": l, "top": t, "width": w, "height": h}
    else:
        with getattr(mss, "MSS", mss.mss)() as sct:
            region = select_region(sct, args.monitor)
    print(f"Vung chup: {region}", flush=True)

    det = Detector(region, None if args.local else args.backend, params, track=not args.no_track,
                   restore_overlay=args.show_in_capture)
    det.start()
    Overlay(region, det, exclude_from_capture=not args.show_in_capture,
            duration=args.duration).root.mainloop()
    det.stop = True
    det.join(timeout=2)
    c = det.counts
    if c:
        print(f"TONG KET: {len(c)} khung | TB so bien/khung: {np.mean(c):.2f} | "
              f"khung co >=1 bien: {np.mean(np.array(c) > 0):.0%}", flush=True)


if __name__ == "__main__":
    main()
