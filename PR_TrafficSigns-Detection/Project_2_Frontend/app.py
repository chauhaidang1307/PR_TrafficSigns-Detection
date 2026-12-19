"""Giao diện Streamlit cho hệ thống nhận diện biển báo giao thông.

Frontend chỉ giao tiếp với backend qua HTTP (FastAPI), KHÔNG nạp model trực tiếp.
Chạy:  streamlit run app.py   (backend phải chạy trước ở BACKEND_URL)
"""
import os
import subprocess
import sys
import tempfile
import time

import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st
from tracker import Tracker
from viz import draw, legend_md

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000")
TIMEOUT = 600
LIVE_PID_FILE = os.path.join(tempfile.gettempdir(), "traffic_sign_screen_live.pid")
SAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples", "signs")


def pid_alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out

st.set_page_config(page_title="Nhận diện biển báo giao thông", layout="wide")


# ---------------------------------------------------------------- HTTP helpers
def api_get(path):
    r = requests.get(f"{BACKEND_URL}{path}", timeout=10)
    r.raise_for_status()
    return r.json()


def api_post(path, name, data, mime, params):
    t0 = time.perf_counter()
    r = requests.post(f"{BACKEND_URL}{path}", files={"file": (name, data, mime)},
                      params=params, timeout=TIMEOUT)
    rtt = (time.perf_counter() - t0) * 1000
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
    return r.json(), rtt



def timing_row(t, rtt=None):
    cols = st.columns(5)
    cols[0].metric("CLAHE", f'{t["clahe_ms"]:.0f} ms')
    cols[1].metric("Model", f'{t["model_ms"]:.0f} ms')
    cols[2].metric("Tổng xử lý", f'{t["total_ms"]:.0f} ms')
    cols[3].metric("FPS", f'{t["fps"]:.1f}')
    if rtt is not None:
        cols[4].metric("Khứ hồi HTTP", f"{rtt:.0f} ms")


def det_table(dets):
    if not dets:
        st.info("Không phát hiện biển báo nào ở ngưỡng confidence hiện tại.")
        return
    df = pd.DataFrame([{"Tên biển": d["class_name_vi"], "Mã": d["class_name"],
                        "Độ tin cậy": f'{d["confidence"]:.0%}',
                        "Vị trí (x1, y1, x2, y2)": ", ".join(f"{v:.0f}" for v in d["bbox_xyxy"])}
                       for d in dets])
    st.dataframe(df, hide_index=True, use_container_width=True)


def write_annotated_video(src_path, frames, out_path, track=True):
    """Vẽ box lên TẤT CẢ frame của video (frame bị bỏ qua dùng kết quả của frame đã xử lý gần nhất)
    và ghi ra WebM (VP8) để trình duyệt phát được. Chỉ vẽ lại kết quả từ API, không chạy model.
    track=True: làm mượt box giữa các frame đã xử lý bằng tracker phía client."""
    tr = Tracker() if track else None
    by_idx = {f["frame_index"]: (tr.update(f["detections"]) if tr else f["detections"]) for f in frames}
    last_idx = frames[-1]["frame_index"]
    cap = cv2.VideoCapture(src_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))
    dets, idx = [], 0
    while idx <= last_idx:
        ok, img = cap.read()
        if not ok:
            break
        dets = by_idx.get(idx, dets)
        writer.write(cv2.cvtColor(draw(img, dets, vi_names=True), cv2.COLOR_RGB2BGR))
        idx += 1
    cap.release()
    writer.release()


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Cấu hình")
try:
    health = api_get("/health")
    info = api_get("/model-info")
except Exception as e:  # backend chưa chạy
    st.error(f"Không kết nối được backend tại {BACKEND_URL}.\n\n"
             f"Hãy chạy backend trước: `uvicorn main:app --port 8000`\n\nChi tiết: {e}")
    st.stop()

st.sidebar.success(f'Backend: {health["status"]} · {health["gpu"] or health["device"]}')
keys = list(info["models"])
model_key = st.sidebar.selectbox(
    "Model", keys, index=keys.index(info["default_model"]),
    format_func=lambda k: info["models"][k]["name"] + (" (mặc định)" if k == info["default_model"] else ""))
m = info["models"][model_key]
use_clahe = st.sidebar.toggle("Áp dụng CLAHE", value=m["default_clahe"], key=f"clahe_{model_key}",
                              help="Mặc định theo cấu hình đã chọn trên tập valid cho từng model.")
conf = st.sidebar.slider("Ngưỡng confidence", 0.05, 0.95, 0.25, 0.05)
mode = st.sidebar.radio("Chế độ", ["Ảnh", "Video", "Màn hình (live)", "Tên biển"])
use_track = st.sidebar.toggle(
    "Tracking (làm mượt box)", value=True, disabled=(mode in ("Ảnh", "Tên biển")),
    help="Video và live: nối kết quả các khung liên tiếp để box bớt giật, bớt nhấp nháy và bớt nhảy tên. "
         "Đổi lại box có thể trễ nhẹ khi biển di chuyển nhanh và còn hiện thêm khoảng 3 khung sau khi biển biến mất.")

with st.sidebar.expander("Thông tin model", expanded=True):
    st.write(m["description"])
    st.dataframe(pd.DataFrame(m["metrics"]).T, use_container_width=True)
    st.caption(info["metrics_note"])
st.sidebar.caption(info["timing_note"])

params = {"model": model_key, "clahe": str(use_clahe).lower(), "conf": conf}

# ---------------------------------------------------------------- main
st.title("Nhận diện biển báo giao thông Việt Nam")
st.caption(f'{info["architecture"]} · {info["num_classes"]} lớp · imgsz {info["imgsz"]}')

if mode == "Ảnh":
    up = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png"])
    compare = st.checkbox(f"So sánh cả {len(keys)} model trên ảnh này")
    if up and st.button("Nhận diện", type="primary"):
        data = up.getvalue()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if not compare:
            res, rtt = api_post("/predict", up.name, data, up.type, params)
            st.subheader(f'{res["model_name"]} · CLAHE: {"bật" if res["clahe"] else "tắt"} · '
                         f'{res["num_detections"]} biển báo')
            timing_row(res["timing"], rtt)
            c1, c2 = st.columns(2)
            c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Ảnh gốc", use_container_width=True)
            c2.image(draw(img, res["detections"]), caption="Kết quả", use_container_width=True)
            st.caption(legend_md())
            det_table(res["detections"])
        else:
            rows, results = [], []
            for k in keys:
                p = {"model": k, "conf": conf}  # mỗi model dùng CLAHE mặc định của nó
                res, _ = api_post("/predict", up.name, data, up.type, p)
                results.append(res)
                rows.append({"Model": res["model_name"], "CLAHE": res["clahe"],
                             "Số biển": res["num_detections"], "FPS": res["timing"]["fps"],
                             "Tổng (ms)": res["timing"]["total_ms"],
                             "Biển phát hiện được": ", ".join(d["class_name_vi"] for d in res["detections"])})
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            cols = st.columns(2)
            for i, res in enumerate(results):
                cols[i % 2].image(draw(img, res["detections"]), caption=res["model_name"],
                                  use_container_width=True)

elif mode == "Tên biển":
    st.subheader("Tên tiếng Việt của các biển báo")
    st.caption("Chỉ đổi tên hiển thị, không ảnh hưởng model hay mã lớp. Bấm **Lưu** để ghi vào backend "
               "(gọi `PUT /class-names-vi`); có hiệu lực ngay cho ảnh, video và live (live cần bật lại). "
               "Backend tự sao lưu file cũ vào `class_names_vi_backups/`. "
               "Ảnh mẫu cắt từ dataset.")
    if "names_msg" in st.session_state:
        st.success(st.session_state.pop("names_msg"))
    current = info["class_names_vi"]
    # khoá widget theo phiên bản tên: tên trên backend đổi thì ô nhập nạp lại giá trị mới
    ver = hashlib.md5(json.dumps(current, sort_keys=True).encode()).hexdigest()[:8]
    with st.form("class_names_form"):
        new = {}
        for code in info["class_names"]:
            c1, c2, c3 = st.columns([1, 4, 4], vertical_alignment="center")
            c1.markdown(f"**{code}**")
            sample = os.path.join(SAMPLES_DIR, f"{code}.jpg")
            if os.path.exists(sample):
                c2.image(sample)
            else:
                c2.caption("(không có ảnh mẫu)")
            new[code] = c3.text_input(code, value=current.get(code, code), key=f"vi_{code}_{ver}",
                                      label_visibility="collapsed")
        saved = st.form_submit_button("Lưu", type="primary")
    if saved:
        changed = {k: v.strip() for k, v in new.items() if v.strip() != current.get(k)}
        if not changed:
            st.info("Không có tên nào thay đổi.")
        elif any(not v for v in changed.values()):
            st.error("Tên không được để trống: " + ", ".join(k for k, v in changed.items() if not v))
        else:
            r = requests.put(f"{BACKEND_URL}/class-names-vi", json={"names": {k: v.strip() for k, v in new.items()}},
                             timeout=10)
            if r.status_code != 200:
                st.error(f"Lưu thất bại (HTTP {r.status_code}): {r.text}")
            else:
                res = r.json()
                st.session_state["names_msg"] = (
                    f'Đã lưu {res["updated"]} tên (bản cũ: {res["backup"]}): ' +
                    "; ".join(f'{k}: "{v["cu"]}" → "{v["moi"]}"' for k, v in res["changed"].items()))
                st.rerun()

elif mode == "Màn hình (live)":
    st.subheader("Nhận diện biển báo trực tiếp trên màn hình")
    st.markdown(
        "1. Mở video cần xem (YouTube, file video…) trên màn hình.\n"
        "2. Bấm **Bật nhận diện live**: một ảnh chụp màn hình hiện ra, **kéo chuột chọn vùng video** "
        "rồi nhấn **Enter** (nhấn Enter không chọn gì = cả màn hình).\n"
        "3. Khung và tên biển được **vẽ thẳng lên video** (lớp phủ trong suốt, vẫn bấm/điều khiển video "
        "bình thường). Góc trên trái vùng video hiện model và FPS.\n"
        "4. Thoát bằng **Ctrl+Shift+Q** hoặc nút **Dừng** bên dưới.")
    st.caption("Chỉ chạy trên Windows, trên máy đang chạy Streamlit. Lớp phủ chỉ gửi ảnh tới backend qua HTTP. "
               "Mặc định lớp phủ được loại khỏi ảnh chụp màn hình để model không nhận diện nhầm khung do chính nó "
               "vẽ; vì vậy Discord/OBS cũng không thấy lớp phủ, trừ khi bật tuỳ chọn bên dưới. "
               "Nếu đổi kích thước/vị trí cửa sổ video, hãy Dừng rồi Bật lại để chọn vùng mới. "
               f"Cấu hình đang dùng: {m['name']} · CLAHE {'bật' if use_clahe else 'tắt'} · conf {conf:.2f}.")
    # PID được lưu ra file (không chỉ trong session) để nút Dừng vẫn tắt được lớp phủ
    # kể cả khi trang web bị tải lại hoặc mở ở tab khác.
    pid = None
    if os.path.exists(LIVE_PID_FILE):
        try:
            pid = int(open(LIVE_PID_FILE).read().strip())
        except ValueError:
            pid = None
    running = pid is not None and pid_alive(pid)
    if pid is not None and not running:
        os.remove(LIVE_PID_FILE)
    show_in_capture = st.checkbox(
        "Hiện overlay khi chia sẻ màn hình (Discord/OBS)", disabled=running,
        help="Bật khi cần livestream; trong Discord phải chia sẻ TOÀN MÀN HÌNH, không phải một cửa sổ. "
             "Vùng overlay trong ảnh chụp được thay bằng điểm ảnh của khung trước trước khi gửi cho model.")
    if show_in_capture:
        st.warning("Đang cho overlay hiện trong ảnh chụp màn hình: chia sẻ **toàn màn hình** trên Discord/OBS. "
                   "Vùng bị khung/nhãn che được thay bằng điểm ảnh của khung trước khi gửi cho model, để model "
                   "không bị chính overlay che mất biển (trước đây gây chớp liên tục). Với ảnh tĩnh cách này "
                   "giữ nguyên kết quả; với video chuyển động nhanh, phần viền quanh biển có thể là điểm ảnh cũ "
                   "nên kết quả có thể kém hơn một chút so với khi tắt tuỳ chọn này.")
    c1, c2 = st.columns(2)
    if c1.button("Bật nhận diện live", type="primary", disabled=running):
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screen_live.py")
        cmd = [sys.executable, script, "--backend", BACKEND_URL, "--model", model_key,
               "--conf", str(conf), "--clahe", str(use_clahe).lower()]
        if show_in_capture:
            cmd.append("--show-in-capture")
        if not use_track:
            cmd.append("--no-track")
        p = subprocess.Popen(cmd, cwd=os.path.dirname(script))
        with open(LIVE_PID_FILE, "w") as f:
            f.write(str(p.pid))
        st.rerun()
    if c2.button("Dừng", disabled=not running):
        # /T: tắt cả cây tiến trình (Python của venv chạy qua một tiến trình trung gian).
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        os.remove(LIVE_PID_FILE)
        st.rerun()
    if running:
        st.success("Nhận diện live đang chạy trên màn hình. Nếu chưa chọn vùng, hãy tìm cửa sổ chọn vùng trên taskbar.")

else:
    up = st.file_uploader("Chọn video", type=["mp4", "mov", "avi", "mkv"])
    c1, c2 = st.columns(2)
    stride = c1.number_input("Xử lý 1 frame mỗi N frame", 1, 30, 1)
    max_frames = c2.number_input("Số frame tối đa", 1, 600, 300)
    if up and st.button("Nhận diện video", type="primary"):
        with st.spinner("Backend đang xử lý video..."):
            res, rtt = api_post("/predict-video", up.name, up.getvalue(), up.type or "video/mp4",
                                {**params, "frame_stride": stride, "max_frames": max_frames})
        # Lưu video tạm phía frontend chỉ để vẽ lại box lên frame (không chạy model).
        for k in ("video_path", "video_out"):
            old = st.session_state.get(k)
            if old and os.path.exists(old):
                os.remove(old)
        fd, path = tempfile.mkstemp(suffix=os.path.splitext(up.name)[1] or ".mp4")
        with os.fdopen(fd, "wb") as f:
            f.write(up.getvalue())
        fd, out = tempfile.mkstemp(suffix=".webm")
        os.close(fd)
        with st.spinner("Đang tạo video kết quả..."):
            write_annotated_video(path, res["frames"], out, track=use_track)
        st.session_state.update(video_res=res, video_rtt=rtt, video_path=path, video_out=out)

    res = st.session_state.get("video_res")
    if res:
        s = res["summary"]
        st.subheader(f'{res["model_name"]} · CLAHE: {"bật" if res["clahe"] else "tắt"} · '
                     f'{res["processed_frames"]} frame đã xử lý')
        cols = st.columns(5)
        cols[0].metric("CLAHE TB", f'{s["avg_clahe_ms"]:.0f} ms')
        cols[1].metric("Model TB", f'{s["avg_model_ms"]:.0f} ms')
        cols[2].metric("Tổng TB / frame", f'{s["avg_total_ms"]:.0f} ms')
        cols[3].metric("FPS trung bình", f'{s["avg_fps"]:.1f}')
        cols[4].metric("Video gốc", f'{res["video"]["fps"]:.0f} FPS')

        frames = res["frames"]
        # Tổng hợp các biển xuất hiện trong video
        agg = {}
        for f in frames:
            for d in f["detections"]:
                a = agg.setdefault(d["class_name"], {"Tên biển": d["class_name_vi"], "Mã": d["class_name"],
                                                     "Số frame": 0, "Độ tin cậy cao nhất": 0.0,
                                                     "Xuất hiện lần đầu (giây)": f["time_s"]})
                a["Số frame"] += 1
                a["Độ tin cậy cao nhất"] = max(a["Độ tin cậy cao nhất"], d["confidence"])
        st.markdown("### Video kết quả")
        st.video(st.session_state["video_out"])
        st.caption(legend_md())
        st.markdown("### Các biển báo phát hiện được trong video")
        if agg:
            df = pd.DataFrame(sorted(agg.values(), key=lambda a: -a["Số frame"]))
            df["Độ tin cậy cao nhất"] = df["Độ tin cậy cao nhất"].map("{:.0%}".format)
            st.dataframe(df, hide_index=True, use_container_width=True)
        else:
            st.info("Không phát hiện biển báo nào.")

        st.markdown("### Xem chi tiết từng frame")
        i = st.slider("Frame đã xử lý", 0, len(frames) - 1, 0)
        fr = frames[i]
        cap = cv2.VideoCapture(st.session_state["video_path"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr["frame_index"])
        ok, img = cap.read()
        cap.release()
        if ok:
            st.image(draw(img, fr["detections"], vi_names=True), use_container_width=True,
                     caption=f'Frame {fr["frame_index"]} · {fr["timing"]["total_ms"]:.0f} ms · '
                             f'{fr["timing"]["fps"]:.1f} FPS')
        det_table(fr["detections"])

        st.markdown("**Thời gian xử lý mỗi frame (ms)**")
        st.line_chart(pd.DataFrame({"total_ms": [f["timing"]["total_ms"] for f in frames]},
                                   index=[f["frame_index"] for f in frames]))
