"""Cắt ký hiệu theo chuyển động cổ tay — dùng chung cho nhập lượt quay (import_web_takes.py) và suy luận trực tiếp
(infer_live.py). Chỉ phụ thuộc numpy.

Một ký hiệu bắt đầu khi cổ tay (đo so với giữa hai vai trong cùng khung, chia cho độ rộng vai) rời vị trí nghỉ hơn
ACTIVE_SW độ rộng vai ít nhất MIN_ACTIVE_S, và kết thúc khi quay về. Cửa sổ 30 khung đặt quanh đoạn đó sao cho, như
tập ViSL, ký hiệu chiếm khoảng 22–23/30 khung với ~LEAD_FRAMES khung nghỉ trước và ~TAIL_FRAMES khung sau, rồi lấy
30 khung cách đều theo thời gian (khung gần nhất, không nội suy).

- Ngoại tuyến (cả clip có sẵn): activity() → active_frames() → sign_window() → pick_indices().
- Trực tuyến (luồng webcam): LiveSegmenter — ước lượng vị trí nghỉ từ các khung nghỉ gần nhất, máy trạng thái
  nghỉ → đang ký → kết thúc, rồi dùng đúng sign_window()/pick_indices() như trên.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from layout import HANDS, L_SHOULDER, L_WRIST, N_POSE, POSE, R_SHOULDER, R_WRIST, SEQUENCE_LENGTH

# Đo trên 931 mẫu ViSL của 30 ký hiệu (cùng cách đo hoạt động, theo vai): ký hiệu chiếm trung vị 22/30 khung,
# trước đó ~3 khung nghỉ, sau đó ~4 khung nghỉ.
REST_DEPTH = 0.8          # cổ tay thấp hơn đường vai ≥ 0,8 độ rộng vai = tư thế nghỉ (như webapp/config.js)
ACTIVE_SW = 0.3           # cổ tay rời vị trí nghỉ hơn 0,3 độ rộng vai = đang làm ký hiệu
LEAD_FRAMES, TAIL_FRAMES = 3, 4
EDGE_S = 0.15             # ký hiệu còn diễn ra trong 0,15 s đầu/cuối clip = bị cắt
MIN_SIGN_S = 0.3          # ngắn hơn: nhiễu, không phải ký hiệu
MIN_ACTIVE_S = 0.1        # đợt "rời nghỉ" ngắn hơn (một hai khung nhiễu) không tính là ký hiệu


# Loại đoạn không phải ký hiệu (chỉ dùng lúc suy luận). Khi tay ra ngoài khung hay chỉ thấy mặt, MediaPipe vẫn ĐOÁN
# vị trí vai/cổ tay; điểm đoán rung nên bộ cắt tưởng là đang ký, còn mô hình luôn chọn 1 trong 30 lớp, kể cả 80–90%.
# Đo trên 323 đoạn cắt từ lượt quay thật (data/drive_check, cùng pipeline trực tiếp): thấy tay ≥ 48% số khung phần
# giữa (99% đoạn ≥ 66%), độ hiện rõ cổ tay (visibility) ≥ 0,87, không đoạn nào bị cắt cưỡng bức vì quá dài.
# 12 đoạn ghi được lúc không ký trước camera (data/live_log/20261130-233229): 11 đoạn bị loại (9 đoạn không thấy tay
# khung nào, 4 đoạn bị cắt vì quá dài, cổ tay 0,12–0,51); đoạn còn lại thấy tay rõ, chỉ chặn được nhờ ngưỡng 60%.
MIN_HAND_FRAC = 0.4       # tỉ lệ khung thấy ít nhất một bàn tay, trong phần ký hiệu của cửa sổ
MIN_WRIST_VIS = 0.6       # trung vị visibility của cổ tay rõ hơn, trong phần ký hiệu
MIN_SIGN_DUR_S = 0.6      # ký hiệu thật ngắn nhất 0,76 s (323 đoạn); đoạn rác lúc chạy thật có cái chỉ 0,3 s mà ra 93%
CORE_FRAMES = SEQUENCE_LENGTH - LEAD_FRAMES - TAIL_FRAMES    # số khung phần ký hiệu trong cửa sổ 30 khung


def _pose(seq: np.ndarray) -> np.ndarray:
    """(T, 1662) → pose (T, 33, 4)."""
    return seq[:, POSE].reshape(len(seq), N_POSE, 4)


def reject_reason(seq: np.ndarray, note: str = "", duration_s: float | None = None) -> str | None:
    """Lý do đoạn (30, 1662) không phải một ký hiệu đáng nhận diện, hoặc None nếu dùng được.
    duration_s: độ dài phần ký hiệu (t_off - t_on), None thì không kiểm tra."""
    if note == "max_len":
        return "quá dài, có lẽ không phải ký hiệu"
    if duration_s is not None and duration_s < MIN_SIGN_DUR_S:
        return f"quá ngắn ({duration_s:.1f} s), có lẽ chỉ là cử động"
    core = seq[LEAD_FRAMES:SEQUENCE_LENGTH - TAIL_FRAMES]
    hand = float((np.abs(core[:, HANDS]).sum(1) > 0).mean())
    if hand < MIN_HAND_FRAC:
        return f"không thấy tay ({hand:.0%} số khung)"
    vis = float(np.median(_pose(core)[:, [L_WRIST, R_WRIST], 3].max(1)))
    if vis < MIN_WRIST_VIS:
        return f"cổ tay không rõ trong khung (visibility {vis:.2f})"
    return None


def wrist_rel(seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T, 1662) → (vị trí hai cổ tay so với giữa vai, theo độ rộng vai (T, 2, 2); khung thấy vai (T,))."""
    pose = _pose(seq)
    ls, rs = pose[:, L_SHOULDER, :2], pose[:, R_SHOULDER, :2]
    seen = pose[:, L_SHOULDER, 3] > 0        # pose có hay không là cho cả 33 điểm, nên xem một vai là đủ
    sw = np.linalg.norm(ls - rs, axis=1)
    sw[~seen | (sw <= 0)] = np.nan
    rel = (pose[:, [L_WRIST, R_WRIST], :2] - ((ls + rs) / 2)[:, None, :]) / sw[:, None, None]
    return rel, seen


def rest_mask(rel: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Khung nghỉ: thấy vai và cả hai cổ tay thấp hơn vai ≥ REST_DEPTH."""
    return seen & (np.nan_to_num(rel[:, :, 1], nan=-1).min(1) >= REST_DEPTH)


def activity(seq: np.ndarray) -> np.ndarray | None:
    """Mức rời tư thế nghỉ của mỗi khung: khoảng cách lớn nhất của hai cổ tay so với vị trí nghỉ, theo độ rộng vai.
    Vị trí cổ tay tính so với giữa hai vai trong CÙNG khung (chia cho độ rộng vai của khung đó), nên camera tự zoom/lia
    (ví dụ tự động căn khung của Windows) hay người hơi lắc không bị tính là làm ký hiệu. Vị trí nghỉ = trung vị các
    khung có cả hai cổ tay thấp hơn vai ≥ REST_DEPTH. None nếu không thấy khung nghỉ nào."""
    rel, seen = wrist_rel(seq)
    if seen.sum() < 2:
        return None
    rest = rest_mask(rel, seen)
    if rest.sum() < 2:
        return None
    base = np.nanmedian(rel[rest], axis=0)
    a = np.linalg.norm(rel - base, axis=2).max(1)
    a[~seen] = np.nan
    return a


def active_frames(a: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Chỉ số các khung đang làm ký hiệu, bỏ các đợt ngắn hơn MIN_ACTIVE_S (nhiễu nhận diện một hai khung)."""
    on = np.nan_to_num(a) > ACTIVE_SW
    keep = np.zeros_like(on)
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            if ts[j] - ts[i] >= MIN_ACTIVE_S:
                keep[i:j + 1] = True
            i = j + 1
        else:
            i += 1
    return np.flatnonzero(keep)


def sign_window(t_on: float, t_off: float, t_first: float, t_last: float) -> tuple[float, float]:
    """Cửa sổ quanh ký hiệu [t_on, t_off]: ký hiệu chiếm (30 - LEAD - TAIL)/30 như ViSL; thiếu khung nghỉ ở mép
    (t_first, t_last) thì lấy tới mép."""
    span = t_off - t_on
    return (max(t_first, t_on - span * LEAD_FRAMES / CORE_FRAMES),
            min(t_last, t_off + span * TAIL_FRAMES / CORE_FRAMES))


def pick_indices(ts: np.ndarray, w0: float, w1: float) -> list[int]:
    """30 khung cách đều theo thời gian trong [w0, w1], lấy khung gần nhất (không nội suy)."""
    return [int(np.abs(ts - t).argmin()) for t in np.linspace(w0, w1, SEQUENCE_LENGTH)]


# ---------------------------------------------------------------- cắt trực tuyến

@dataclass
class Segment:
    seq: np.ndarray                 # (30, 1662)
    t_on: float                     # ký hiệu bắt đầu / kết thúc (giây, theo đồng hồ của luồng)
    t_off: float
    w0: float                       # cửa sổ đã lấy 30 khung
    w1: float
    payloads: list[Any] = field(default_factory=list)   # dữ liệu kèm theo của 30 khung đã chọn (ví dụ ảnh)
    note: str = ""                  # "cut_start" / "max_len" / "eof" nếu cửa sổ không trọn vẹn


class LiveSegmenter:
    """Cắt ký hiệu từ luồng khung liên tục, cùng quy tắc với import_web_takes.py.

    Khác bản ngoại tuyến ở hai điểm bắt buộc phải có khi chạy trực tiếp:
      - Vị trí nghỉ = trung vị các khung nghỉ gần nhất (rest_frames khung), thay vì trung vị cả clip.
      - Ký hiệu kết thúc khi cổ tay về nghỉ đủ end_hold_s (và đủ khung cho phần đuôi cửa sổ); các đợt rời nghỉ cách
        nhau ngắn hơn thế được gộp vào cùng một ký hiệu, như ngoại tuyến lấy từ đợt đầu tới đợt cuối của clip.
    push() trả về Segment khi một ký hiệu vừa xong; flush() khi hết luồng."""

    def __init__(self, end_hold_s: float = 0.5, max_sign_s: float = 6.0, rest_frames: int = 45,
                 buffer_s: float = 12.0):
        self.end_hold_s, self.max_sign_s, self.buffer_s = end_hold_s, max_sign_s, buffer_s
        self.rest_hist: deque[np.ndarray] = deque(maxlen=rest_frames)
        self.buf: deque[tuple[float, np.ndarray, float, Any]] = deque()   # (t, vec, activity, payload)
        self.signing = False
        self.run_start: float | None = None    # đầu đợt "rời nghỉ" hiện tại
        self.t_on = self.t_off = 0.0
        self.need_rest = False                  # sau khi cắt cưỡng bức vì quá dài: chờ về nghỉ rồi mới bắt ký hiệu mới
        self.last_activity = float("nan")
        self.t_first: float | None = None       # khung đầu tiên của luồng (để biết ký hiệu có bị cắt đầu)

    @property
    def has_rest(self) -> bool:
        return len(self.rest_hist) >= 2

    @property
    def state(self) -> str:
        if self.signing:
            return "signing"
        return "rest" if self.has_rest else "no_rest"

    def push(self, t: float, vec: np.ndarray, payload: Any = None) -> Segment | None:
        if self.t_first is None:
            self.t_first = t
        rel, seen = wrist_rel(vec[None])
        if rest_mask(rel, seen)[0]:
            self.rest_hist.append(rel[0])
        a = float("nan")
        if seen[0] and self.has_rest:
            a = float(np.linalg.norm(rel[0] - np.nanmedian(np.stack(self.rest_hist), axis=0), axis=1).max())
        self.last_activity = a
        self.buf.append((t, vec, a, payload))
        on = np.nan_to_num(a) > ACTIVE_SW

        out = None
        if on:
            if self.run_start is None:
                self.run_start = t
            qualified = t - self.run_start >= MIN_ACTIVE_S
            if not self.signing and qualified and not self.need_rest:
                self.signing, self.t_on = True, self.run_start
            if self.signing and qualified:
                self.t_off = t
        else:
            self.run_start = None
            self.need_rest = False
        if self.signing:
            if t - self.t_on > self.max_sign_s:
                self.t_off = t
                out = self._finish("max_len")
                self.need_rest = True
            else:
                tail = (self.t_off - self.t_on) * TAIL_FRAMES / CORE_FRAMES
                in_run = self.run_start is not None and self.run_start > self.t_off   # đợt mới, chưa đủ dài
                if not in_run and t - self.t_off >= max(self.end_hold_s, tail):
                    out = self._finish("")
        self._prune(t)
        return out

    def flush(self) -> Segment | None:
        """Hết luồng giữa chừng một ký hiệu: cắt luôn (phần đuôi có thể thiếu)."""
        if not self.signing:
            return None
        return self._finish("eof")

    def _finish(self, note: str) -> Segment | None:
        self.signing = False
        self.run_start = None
        if self.t_off - self.t_on < MIN_SIGN_S:
            return None
        ts = np.array([b[0] for b in self.buf])
        w0, w1 = sign_window(self.t_on, self.t_off, ts[0], ts[-1])
        if not note and self.t_on - self.t_first < EDGE_S:
            note = "cut_start"
        pick = pick_indices(ts, w0, w1)
        seq = np.stack([self.buf[i][1] for i in pick]).astype(np.float32)
        return Segment(seq, self.t_on, self.t_off, w0, w1, [self.buf[i][3] for i in pick], note)

    def _prune(self, t: float) -> None:
        keep_from = t - self.buffer_s
        if self.signing:      # giữ đủ khung nghỉ trước ký hiệu cho phần đầu cửa sổ
            keep_from = min(keep_from, self.t_on - max(self.max_sign_s, 2.0))
        while self.buf and self.buf[0][0] < keep_from:
            self.buf.popleft()
