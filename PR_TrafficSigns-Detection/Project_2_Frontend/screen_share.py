"""Nhận diện màn hình qua component trình duyệt của Streamlit."""

import base64
from io import BytesIO
from pathlib import Path

import cv2
from PIL import Image
import streamlit as st

import backend
from tracker import Tracker


FRAME_EDGE = 960
MAX_ENCODED_FRAME = 1024 * 1024
COMPONENT_KEY = "traffic_screen_share"
RESULT_KEY = "traffic_screen_share_result"
TRACKER_KEY = "traffic_screen_share_tracker"

HTML = """
<div class="controls">
  <button type="button" class="start">Chia sẻ màn hình</button>
  <button type="button" class="stop" disabled>Dừng chia sẻ</button>
</div>
<p class="status" role="status">Chọn tab hoặc cửa sổ có video cần nhận diện.</p>
<video muted playsinline hidden></video>
<canvas class="preview" aria-label="Khung hình nhận diện" hidden></canvas>
"""

CSS = """
.controls { display: flex; flex-wrap: wrap; gap: .65rem; }
button { font: inherit; padding: .45rem .8rem; border-radius: .5rem; cursor: pointer;
  background: var(--st-background-color); color: var(--st-text-color);
  border: 1px solid color-mix(in srgb, var(--st-text-color), transparent 70%); }
.start { background: var(--st-primary-color, #d72f45); color: #fff; }
button:disabled { opacity: .5; cursor: default; }
.status { margin: .65rem 0; overflow-wrap: anywhere; }
.preview { max-width: 100%; height: auto; border-radius: .5rem; background: #111; }
"""

screen_component = st.components.v2.component(
    "traffic_screen_share", html=HTML, css=CSS,
    js=Path(__file__).with_suffix(".js").read_text(encoding="utf-8"),
)


def _decode_frame(encoded):
    if not isinstance(encoded, str) or len(encoded) > MAX_ENCODED_FRAME:
        raise ValueError("Khung hình quá lớn hoặc không hợp lệ.")
    raw = base64.b64decode(encoded, validate=True)
    with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
        if max(image.size) > FRAME_EDGE:
            raise ValueError("Kích thước khung hình vượt giới hạn.")
    return raw


def _process_frame(params, use_track):
    event = st.session_state.get(COMPONENT_KEY, {}).get("frame")
    if not isinstance(event, dict):
        return
    session = event.get("session")
    sequence = event.get("sequence")
    if not isinstance(session, str) or len(session) > 40 or type(sequence) is not int:
        return
    reply = {"session": session, "sequence": sequence}
    try:
        raw = _decode_frame(event.get("jpeg"))
        result = backend.predict_image(raw, **params)
        detections = result["detections"]
        if use_track:
            tracker_key = (session, params["model"], params["clahe"], params["conf"])
            state = st.session_state.get(TRACKER_KEY)
            if state is None or state[0] != tracker_key:
                state = (tracker_key, Tracker())
                st.session_state[TRACKER_KEY] = state
            detections = state[1].update(detections)
        else:
            st.session_state.pop(TRACKER_KEY, None)
        reply.update(detections=detections[:100], count=len(result["detections"]),
                     model=result["model_name"], ms=result["timing"]["total_ms"])
    except (ValueError, OSError, cv2.error):
        reply["error"] = "Không đọc được khung hình đã chia sẻ."
    except RuntimeError:
        reply["error"] = "Không xử lý được khung hình. Hãy dừng chia sẻ và thử lại."
    st.session_state[RESULT_KEY] = reply


@st.fragment
def show_screen_share(params, use_track):
    st.caption("Các khung hình từ nguồn bạn chọn được gửi đến app để nhận diện. "
               "Kết quả xuất hiện bên dưới. App không yêu cầu chia sẻ âm thanh.")
    screen_component(
        key=COMPONENT_KEY,
        data={"reply": st.session_state.get(RESULT_KEY), "frameEdge": FRAME_EDGE},
        on_frame_change=lambda: _process_frame(params, use_track),
    )
