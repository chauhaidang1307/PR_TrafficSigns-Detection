const instances = new WeakMap();
const frameInterval = 400;
const responseTimeout = 60000;

function createCapture(root) {
  const start = root.querySelector(".start");
  const stop = root.querySelector(".stop");
  const status = root.querySelector(".status");
  const video = root.querySelector("video");
  const preview = root.querySelector(".preview");
  const output = preview.getContext("2d");
  const frame = document.createElement("canvas");
  const input = frame.getContext("2d");
  const supported = Boolean(navigator.mediaDevices?.getDisplayMedia && input && output);
  let stream = null;
  let session = null;
  let sequence = 0;
  let inFlight = null;
  let timer;
  let timeout;

  const state = { data: {}, send: null, revision: 0 };

  function stopCapture(message) {
    session = null;
    clearTimeout(timer);
    clearTimeout(timeout);
    inFlight = null;
    stream?.getTracks().forEach(track => track.stop());
    stream = null;
    video.srcObject = null;
    preview.hidden = true;
    preview.width = 0;
    frame.width = 0;
    start.disabled = !supported;
    stop.disabled = true;
    status.textContent = message;
  }

  function drawResult(detections) {
    preview.width = frame.width;
    preview.height = frame.height;
    preview.hidden = false;
    output.drawImage(frame, 0, 0);
    const fontSize = Math.max(13, Math.round(frame.width / 58));
    output.font = `600 ${fontSize}px system-ui`;
    output.textBaseline = "top";
    output.lineWidth = 2;
    output.strokeStyle = "#34d399";
    for (const detection of detections) {
      const [x1, y1, x2, y2] = detection.bbox_xyxy;
      output.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const label = `${detection.class_name_vi} ${Math.round(detection.confidence * 100)}%`;
      const width = Math.min(output.measureText(label).width + 10, preview.width);
      const x = Math.max(0, Math.min(x1, preview.width - width));
      const y = Math.max(0, y1 - fontSize - 6);
      output.fillStyle = "#064e3b";
      output.fillRect(x, y, width, fontSize + 6);
      output.fillStyle = "#fff";
      output.fillText(label, x + 5, y + 3, width - 10);
    }
  }

  function sendFrame() {
    if (!session || !stream || inFlight) return;
    if (!video.videoWidth || !video.videoHeight) {
      timer = setTimeout(sendFrame, 100);
      return;
    }
    const scale = Math.min(1, state.data.frameEdge / Math.max(video.videoWidth, video.videoHeight));
    frame.width = Math.max(1, Math.floor(video.videoWidth * scale));
    frame.height = Math.max(1, Math.floor(video.videoHeight * scale));
    input.drawImage(video, 0, 0, frame.width, frame.height);
    if (preview.hidden) drawResult([]);
    const jpeg = frame.toDataURL("image/jpeg", 0.72).split(",", 2)[1];
    inFlight = { sequence: ++sequence, at: performance.now() };
    timeout = setTimeout(() => stopCapture("App phản hồi quá lâu. Hãy bấm chia sẻ để thử lại."),
      responseTimeout);
    state.send("frame", { session, sequence, jpeg });
  }

  state.showReply = function (reply) {
    if (!inFlight || !reply || reply.session !== session || reply.sequence !== inFlight.sequence) return;
    clearTimeout(timeout);
    const elapsed = performance.now() - inFlight.at;
    inFlight = null;
    if (reply.error) {
      stopCapture(reply.error);
      return;
    }
    drawResult(reply.detections);
    status.textContent = `${reply.model} · ${reply.count} biển báo · ${Math.round(reply.ms)} ms xử lý`;
    timer = setTimeout(sendFrame, Math.max(0, frameInterval - elapsed));
  };

  async function beginCapture() {
    if (!supported || session) return;
    const requestSession = crypto.randomUUID();
    session = requestSession;
    start.disabled = true;
    stop.disabled = false;
    status.textContent = "Chọn một tab, cửa sổ hoặc màn hình để chia sẻ.";
    try {
      const chosen = await navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: { ideal: 5, max: 10 } }, audio: false,
      });
      if (session !== requestSession) {
        chosen.getTracks().forEach(track => track.stop());
        return;
      }
      stream = chosen;
      const track = stream.getVideoTracks()[0];
      if (!track || track.readyState === "ended") {
        stopCapture("Nguồn chia sẻ không còn khả dụng.");
        return;
      }
      track.addEventListener("ended", () => {
        if (session === requestSession) stopCapture("Đã dừng chia sẻ màn hình.");
      }, { once: true });
      video.srcObject = stream;
      await video.play();
      if (session !== requestSession) return;
      status.textContent = "Đang xử lý khung hình đầu tiên…";
      sendFrame();
    } catch (error) {
      if (session !== requestSession) return;
      const message = error.name === "NotAllowedError"
        ? "Chưa có quyền chia sẻ. Hãy bấm lại và chọn nguồn trong hộp thoại trình duyệt."
        : "Không mở được nguồn chia sẻ. Hãy thử chọn tab hoặc cửa sổ khác.";
      stopCapture(message);
    }
  }

  const end = () => stopCapture("Đã dừng chia sẻ màn hình.");
  start.addEventListener("click", beginCapture);
  stop.addEventListener("click", end);
  window.addEventListener("pagehide", end);
  if (!supported) stopCapture("Trình duyệt này chưa hỗ trợ chia sẻ màn hình. Hãy thử Chrome hoặc Edge trên máy tính.");
  state.dispose = () => {
    end();
    window.removeEventListener("pagehide", end);
    start.removeEventListener("click", beginCapture);
    stop.removeEventListener("click", end);
    instances.delete(root);
  };
  return state;
}

export default function ({ parentElement, data, setTriggerValue }) {
  let state = instances.get(parentElement);
  if (!state) {
    state = createCapture(parentElement);
    instances.set(parentElement, state);
  }
  state.data = data;
  state.send = setTriggerValue;
  const revision = ++state.revision;
  state.showReply(data.reply);
  return () => queueMicrotask(() => {
    if (state.revision === revision) state.dispose();
  });
}
