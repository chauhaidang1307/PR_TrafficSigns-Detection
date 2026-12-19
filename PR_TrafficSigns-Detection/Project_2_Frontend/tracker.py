"""Bộ tracking nhẹ phía client để box hiển thị ổn định giữa các khung hình (live / video).

Backend nhận diện từng ảnh độc lập; ở đây ta nối kết quả các khung liên tiếp lại:
- Mỗi track giữ tâm, kích thước và VẬN TỐC; mỗi khung dự đoán vị trí mới theo vận tốc.
- Ghép box mới với track theo khoảng cách từ tâm box tới vị trí dự đoán, chia cho kích thước
  box (biển báo rất nhỏ nên ghép theo IoU dễ thất bại khi biển di chuyển nhanh).
- Cập nhật bằng bộ lọc alpha-beta (làm mượt vị trí + vận tốc), kích thước làm mượt bằng EMA
  -> hết rung.
- Giữ track thêm vài khung khi model bỏ sót (vẫn trôi theo vận tốc) -> hết nhấp nháy.
- Chỉ hiện track đã xuất hiện >= min_hits khung -> lọc dự đoán sai thoáng qua.
- Tên biển = lớp có tổng confidence lớn nhất trong vài khung gần nhất -> hết nhảy tên.
Chỉ dùng kết quả JSON từ API, không chạy model. Không cần thư viện ngoài.
"""
from collections import deque
import math


def _cxcywh(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]


class _Track:
    def __init__(self, tid, det, vote_window):
        self.id = tid
        self.cx, self.cy, self.w, self.h = _cxcywh(det["bbox_xyxy"])
        self.vx = self.vy = 0.0
        self.hits, self.missed = 1, 0
        self.votes = deque(maxlen=vote_window)
        self.votes.append(self._vote(det))

    @staticmethod
    def _vote(det):
        return det["class_id"], det["class_name"], det["class_name_vi"], det["confidence"]

    def predict(self):
        self.cx += self.vx
        self.cy += self.vy

    def update(self, det, alpha, beta):
        zx, zy, zw, zh = _cxcywh(det["bbox_xyxy"])
        rx, ry = zx - self.cx, zy - self.cy          # sai lệch so với vị trí dự đoán
        self.cx += alpha * rx
        self.cy += alpha * ry
        self.vx += beta * rx
        self.vy += beta * ry
        self.w += alpha * (zw - self.w)
        self.h += alpha * (zh - self.h)
        self.hits += 1
        self.missed = 0
        self.votes.append(self._vote(det))

    def box(self):
        return [self.cx - self.w / 2, self.cy - self.h / 2, self.cx + self.w / 2, self.cy + self.h / 2]

    def label(self):
        score, info, count = {}, {}, {}
        for cid, name, name_vi, conf in self.votes:
            score[cid] = score.get(cid, 0.0) + conf
            count[cid] = count.get(cid, 0) + 1
            info[cid] = (name, name_vi)
        cid = max(score, key=score.get)
        return cid, info[cid][0], info[cid][1], score[cid] / count[cid]


class Tracker:
    def __init__(self, gate=0.8, alpha=0.85, beta=0.3, max_missed=3, min_hits=2, vote_window=8):
        """gate: ghép nếu khoảng cách tâm <= gate x kích thước box. Để nhỏ vì biển thường đứng sát
            nhau trên cùng một cột; gate lớn dễ ghép nhầm sang biển kế bên rồi đổi tên sai.
        alpha/beta: mức tin vào đo đạc mới cho vị trí/vận tốc (alpha=1, beta=0: không làm mượt).
        max_missed: số khung liên tiếp được giữ track khi model bỏ sót (~0,12 s ở 25 FPS); giữ lâu
            hơn thì box cũ dễ nằm sai chỗ.
        Các giá trị mặc định chọn theo phép thử trên chuỗi frame có nhãn của dataset và dữ liệu giả lập."""
        self.gate, self.alpha, self.beta = gate, alpha, beta
        self.max_missed, self.min_hits, self.vote_window = max_missed, min_hits, vote_window
        self.tracks, self._next_id = [], 1

    def update(self, detections):
        """Nhận detections của khung hiện tại, trả về các box nên hiển thị (cùng định dạng API)."""
        for t in self.tracks:
            t.predict()
        pairs = []
        for ti, t in enumerate(self.tracks):
            for di, d in enumerate(detections):
                zx, zy, zw, zh = _cxcywh(d["bbox_xyxy"])
                size = max(t.w, t.h, zw, zh, 1.0)
                dist = math.hypot(zx - t.cx, zy - t.cy) / size
                if dist <= self.gate:
                    pairs.append((dist, ti, di))
        used_t, used_d = set(), set()
        for _, ti, di in sorted(pairs):  # ghép tham lam, cặp gần nhất trước
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.tracks[ti].update(detections[di], self.alpha, self.beta)
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1
                t.vx *= 0.7   # mất dấu: giảm dần vận tốc để box không trôi quá xa
                t.vy *= 0.7
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        for di, d in enumerate(detections):
            if di not in used_d:
                self.tracks.append(_Track(self._next_id, d, self.vote_window))
                self._next_id += 1

        out = []
        for t in self.tracks:
            if t.hits < self.min_hits:
                continue
            cid, name, name_vi, conf = t.label()
            out.append({"track_id": t.id, "class_id": cid, "class_name": name, "class_name_vi": name_vi,
                        "confidence": round(conf, 4), "bbox_xyxy": [round(v, 1) for v in t.box()],
                        "missed": t.missed})
        return out
