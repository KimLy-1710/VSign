"""Nhận diện ký hiệu trực tiếp từ webcam (hoặc từ file video / zip web app) để kiểm tra mô hình với dữ liệu thực tế.

Luồng xử lý giống hệt lúc tạo dữ liệu train (import_web_takes.py):
  khung camera → cắt vuông giữa (keypoints.center_square) → MediaPipe Holistic trên khung CHƯA lật gương
  → vector 1662 → segment.LiveSegmenter cắt từng ký hiệu (cổ tay rời tư thế nghỉ rồi quay về, cửa sổ có ~3 khung
  nghỉ trước, ~4 khung sau, lấy lại 30 khung cách đều) → features.preprocess(seq, config["features"]) → model.tflite.
Không dùng cửa sổ trượt cố định. Mỗi khung camera đều đưa qua Holistic (như importer chạy trên mọi khung của clip).

Cách làm ký hiệu trước camera: đứng/ngồi thấy rõ hai vai, hai tay buông thấp (tư thế nghỉ) cho tới khi màn hình báo
"Sẵn sàng", làm ký hiệu, rồi hạ tay về nghỉ ~1 s. Kết quả hiện trên màn hình và in ra terminal.

Cách dùng:
    python infer_live.py                                   # webcam, mô hình mặc định
    python infer_live.py --camera 1 --save                 # camera khác; ghi mỗi ký hiệu vào data/live_log/
    python infer_live.py --ensemble "runs/seeds/s*/*_transformer_upper_xy"   # trung bình xác suất nhiều run
    python infer_live.py --video data/drive_check/trongnhan/buoi2           # chạy trên zip/video, có chấm điểm
    python infer_live.py --video clip.mp4 --show           # file video, có cửa sổ xem
Phím trong cửa sổ: Q / ESC thoát.

Đoạn không phải ký hiệu (không thấy tay, cổ tay không rõ, quá dài: segment.reject_reason) bị bỏ qua, không đưa vào mô
hình. Kết quả dưới --min-conf chỉ in ra, không gửi MQTT (trừ khi --publish-unsure).
"""
from __future__ import annotations

import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import glob
import json
import re
import sys
import time
import warnings
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import features
import keypoints as kp
from import_web_takes import read_video, review_sheet
from segment import ACTIVE_SW, LiveSegmenter, Segment, reject_reason

warnings.filterwarnings("ignore", message=r"(?s).*tf.lite.Interpreter is deprecated")

ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / "runs" / "20261129-124732_transformer_upper_xy"
NAME_RE = re.compile(r"^([a-z0-9]+)_s([12])_(\d{2})_([a-z0-9_]+)_")   # tên lượt web app → nhãn đúng (để chấm điểm)
VIDEO_EXT = {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"}
VIEW = 720                                  # cạnh cửa sổ hiển thị (px)
FONT_PATHS = ["/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
              "/Library/Fonts/Arial Unicode.ttf", "C:/Windows/Fonts/arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


# ---------------------------------------------------------------- mô hình

class Predictor:
    """Một hoặc nhiều run (thư mục có model.tflite + config.json); nhiều run thì trung bình xác suất."""

    def __init__(self, run_dirs: list[Path]):
        import tensorflow as tf

        self.models = []
        labels = None
        for d in run_dirs:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            it = tf.lite.Interpreter(model_path=str(d / "model.tflite"))
            i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
            it.resize_tensor_input(i_in, [1, cfg["sequence_length"], cfg["n_features"]])
            it.allocate_tensors()
            names = [(l["slug"], l["text"]) for l in cfg["labels"]]
            if labels is not None and names != labels:
                sys.exit(f"Run {d} có danh sách nhãn khác các run trước — không ensemble được.")
            labels = names
            self.models.append((d, cfg["features"], it, i_in, i_out))
        self.labels = labels

    def __call__(self, seq: np.ndarray) -> np.ndarray:
        probs = []
        for _, feat, it, i_in, i_out in self.models:
            it.set_tensor(i_in, features.preprocess(seq, feat)[None])
            it.invoke()
            probs.append(it.get_tensor(i_out)[0])
        return np.mean(probs, axis=0)

    def describe(self) -> str:
        return ", ".join(f"{d.relative_to(ROOT) if d.is_relative_to(ROOT) else d} [{f}]" for d, f, *_ in self.models)


def resolve_runs(args) -> list[Path]:
    pats = args.ensemble or [args.run]
    dirs = []
    for p in pats:
        hits = sorted(glob.glob(str(Path(p).expanduser()))) or [p]
        dirs += [Path(h).resolve() for h in hits]
    bad = [d for d in dirs if not (d / "model.tflite").exists() or not (d / "config.json").exists()]
    if bad:
        sys.exit("Không thấy model.tflite / config.json trong: " + ", ".join(map(str, bad)))
    return dirs


# ---------------------------------------------------------------- nguồn khung hình

def zip_video(path: Path) -> tuple[list[np.ndarray], np.ndarray]:
    """Clip video.webm/mp4 trong zip web app → (khung, thời điểm giây), giải mã đúng như import_web_takes.py."""
    with zipfile.ZipFile(path) as z:
        vids = [n for n in z.namelist() if n.startswith("video.")]
        if not vids:
            raise ValueError("zip không có video.*")
        return read_video(vids[0], z.read(vids[0]))


def file_frames(path: Path):
    """File video → lần lượt (khung BGR, thời điểm giây). Thiếu timestamp thì suy từ FPS của file."""
    if path.suffix.lower() == ".zip":
        frames, ts = zip_video(path)
        yield from zip(frames, ts)
        return
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("không mở được video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i, last = 0, -1.0
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not t > last:
                t = i / fps if i / fps > last else last + 1 / fps
            last = t
            i += 1
            yield im, t
    finally:               # cả khi người dùng bấm thoát giữa chừng
        cap.release()


def expand_inputs(items: list[str]) -> list[Path]:
    out = []
    for it in items:
        p = Path(it).expanduser()
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.suffix.lower() in VIDEO_EXT | {".zip"}
                          and "_rejected" not in q.relative_to(p).parts)
        elif p.exists():
            out.append(p)
        else:
            out += [Path(g) for g in sorted(glob.glob(str(p)))]
    return out


def true_label(path: Path) -> str | None:
    m = NAME_RE.match(path.stem)
    return m.group(4) if m else None


# ---------------------------------------------------------------- hiển thị

class Overlay:
    """Viết chữ tiếng Việt có dấu bằng Pillow (cv2.putText không có dấu)."""

    def __init__(self):
        from PIL import ImageFont
        self.fonts = {}
        path = next((p for p in FONT_PATHS if Path(p).exists()), None)
        for size in (18, 24, 40):
            self.fonts[size] = ImageFont.truetype(path, size) if path else ImageFont.load_default()

    def draw(self, img: np.ndarray, items: list[tuple[str, tuple[int, int], tuple[int, int, int], int]]) -> np.ndarray:
        from PIL import Image, ImageDraw
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for text, xy, rgb, size in items:
            d.text(xy, text, font=self.fonts[size], fill=rgb, stroke_width=3, stroke_fill=(0, 0, 0))
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


STATE_TEXT = {"no_rest": ("Hạ hai tay xuống thấp (tư thế nghỉ)…", (255, 160, 0)),
              "rest": ("Sẵn sàng — làm ký hiệu", (0, 230, 0)),
              "signing": ("Đang ký…", (255, 80, 80))}


def render(crop: np.ndarray, result, seg: LiveSegmenter, history: list[dict], fps: float, ov: Overlay) -> np.ndarray:
    img = crop.copy()
    kp.draw_landmarks(img, result)
    img = cv2.resize(cv2.flip(img, 1), (VIEW, VIEW))
    # thanh mức rời nghỉ; vạch đỏ = ngưỡng ACTIVE_SW
    w = int(min(np.nan_to_num(seg.last_activity), 1.0) * 200)      # thanh đầy = rời nghỉ 1 độ rộng vai
    cv2.rectangle(img, (10, 52), (210, 64), (60, 60, 60), -1)
    cv2.rectangle(img, (10, 52), (10 + w, 64), (0, 0, 255) if seg.signing else (0, 200, 0), -1)
    x_thr = 10 + int(ACTIVE_SW * 200)
    cv2.line(img, (x_thr, 48), (x_thr, 68), (255, 255, 255), 2)
    text, color = STATE_TEXT[seg.state]
    items = [(text, (10, 12), color, 24), (f"{fps:4.1f} khung/s", (VIEW - 130, 12), (200, 200, 200), 18)]
    if history:
        img[VIEW - 170:] = (img[VIEW - 170:] * 0.45).astype(np.uint8)    # nền tối cho phần kết quả
        h = history[-1]
        top = h["top"]
        head = top[0]["text"] if h["sure"] else f"Không chắc ({top[0]['text']}?)"
        items.append((head, (10, VIEW - 160), (255, 255, 0) if h["sure"] else (255, 160, 0), 40))
        for k, t in enumerate(top):
            items.append((f"{k + 1}. {t['text']}  {t['p']:.0%}", (14, VIEW - 108 + 26 * k), (255, 255, 255), 18))
        older = "  ·  ".join(x["top"][0]["text"] if x["sure"] else "?" for x in history[-6:-1])
        if older:
            items.append(("Trước: " + older, (10, VIEW - 30), (180, 180, 180), 18))
    return ov.draw(img, items)


# ---------------------------------------------------------------- xử lý một ký hiệu

def parse_broker(broker: str) -> tuple[str, int]:
    """'host' hoặc 'host:port' → (host, port); không ghi cổng thì 1883."""
    host, _, port = broker.partition(":")
    return host, int(port or 1883)


def connect_mqtt(broker: str):
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        sys.exit("Cần paho-mqtt cho --mqtt: pip install paho-mqtt")
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.connect(*parse_broker(broker))
    client.loop_start()
    return client


def new_log_dir(base: Path | None = None) -> Path:
    """Thư mục ghi các ký hiệu của lần chạy này: <base>/<ngày-giờ>/ (mặc định data/live_log/)."""
    d = (base or ROOT / "data" / "live_log") / datetime.now().strftime("%Y%m%d-%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    print(f"Ghi mỗi ký hiệu vào {d}")
    return d


class Sink:
    """Nhận mỗi ký hiệu đã cắt: dự đoán, in ra, ghi log, publish MQTT.

    min_conf: top-1 dưới mức này là "không chắc" (chỉ in/ghi log, không publish trừ khi publish_unsure).
    no_gate: không loại đoạn không phải ký hiệu (segment.reject_reason).
    save_dir: thư mục ghi .npy/.json/ảnh từng đoạn (new_log_dir), None thì không ghi.
    mqtt: client paho đã kết nối (connect_mqtt), None thì không publish."""

    def __init__(self, predictor: Predictor, *, min_conf: float = 0.6, no_gate: bool = False,
                 publish_unsure: bool = False, topic: str = "sign/prediction", save_dir: Path | None = None,
                 mqtt=None):
        self.pred = predictor
        self.min_conf, self.no_gate, self.publish_unsure = min_conf, no_gate, publish_unsure
        self.topic, self.save_dir, self.mqtt = topic, save_dir, mqtt
        self.history: list[dict] = []
        self.n = 0
        self.skipped = 0              # đoạn bị loại vì không phải ký hiệu
        self.n_saved_skip = 0         # trong đó đã ghi ra save_dir
        self.published = 0            # kết quả đã gửi lên MQTT
        self.last_skip = ""           # lý do gần nhất một đoạn không được gửi (để báo người ký)

    def __call__(self, s: Segment, source: str = "") -> dict | None:
        """Nhận diện một đoạn. Trả về None nếu đoạn bị loại (không phải ký hiệu); khi đó không publish gì."""
        reason = None if self.no_gate else reject_reason(s.seq, s.note, s.t_off - s.t_on)
        if reason:
            self._skip(s, reason)
            return None
        probs = self.pred(s.seq)
        order = np.argsort(probs)[::-1][:3]
        top = [{"label": self.pred.labels[i][0], "text": self.pred.labels[i][1], "p": float(probs[i])} for i in order]
        self.n += 1
        rec = {"n": self.n, "time": datetime.now().isoformat(timespec="seconds"), "source": source,
               "top": top, "sure": top[0]["p"] >= self.min_conf,
               "sign_s": [round(s.t_on, 2), round(s.t_off, 2)], "window_s": [round(s.w0, 2), round(s.w1, 2)],
               "note": s.note}
        self.history.append(rec)
        tops = " | ".join(f"{t['text']} {t['p']:.0%}" for t in top)
        flag = "" if rec["sure"] else "  (không chắc)"
        note = f" [{s.note}]" if s.note else ""
        print(f"#{self.n:<3} {tops}{flag}   ký hiệu {s.t_on:.2f}–{s.t_off:.2f}s ({s.t_off - s.t_on:.1f}s){note}")
        if self.save_dir:
            slugs = " | ".join(f"{t['label']} {t['p']:.0%}" for t in top)   # cv2 không viết được chữ có dấu
            self._save(f"{self.n:03d}_{top[0]['label']}_{round(top[0]['p'] * 100):02d}", s, slugs, rec)
        self.last_skip = "" if rec["sure"] else f"độ tin cậy thấp ({top[0]['p']:.0%})"
        # Kết quả không chắc chỉ in ra / ghi log, không gửi ESP32 (trừ khi publish_unsure).
        if self.mqtt and (rec["sure"] or self.publish_unsure):
            self._publish(rec)
        return rec

    def _skip(self, s: Segment, reason: str) -> None:
        self.skipped += 1
        self.last_skip = reason
        print(f"  -  bỏ qua đoạn {s.t_on:.2f}–{s.t_off:.2f}s: {reason}")
        if self.save_dir and s.payloads and all(p is not None for p in s.payloads):
            self.n_saved_skip += 1
            self._save(f"skip_{self.n_saved_skip:03d}", s, reason)

    def _save(self, stem: str, s: Segment, caption: str, rec: dict | None = None) -> None:
        """Ghi chuỗi keypoints, bản ghi kết quả (nếu có) và ảnh 30 khung (nếu luồng có giữ ảnh)."""
        np.save(self.save_dir / f"{stem}.npy", s.seq)
        if rec is not None:
            (self.save_dir / f"{stem}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        if s.payloads and all(p is not None for p in s.payloads):
            review_sheet(s.payloads, f"{stem}  [{s.w0:.2f}-{s.w1:.2f}s] {caption}", self.save_dir / f"{stem}.jpg")

    def _publish(self, rec: dict) -> None:
        top = rec["top"]
        self.published += 1
        msg = {"label": top[0]["label"], "text": top[0]["text"], "confidence": round(top[0]["p"], 4),
               "sure": rec["sure"], "timestamp": rec["time"],
               "top3": [{**t, "p": round(t["p"], 4)} for t in top]}
        self.mqtt.publish(self.topic, json.dumps(msg, ensure_ascii=False), qos=1)


# ---------------------------------------------------------------- vòng lặp

def run_stream(frames, sink: Sink, args, show: bool, source: str = "", ov: Overlay | None = None):
    """Đưa từng (khung, t) qua Holistic + bộ cắt (mỗi luồng một Holistic mới, như importer mỗi clip).
    Trả về (danh sách kết quả, đã bấm thoát?)."""
    seg = LiveSegmenter(end_hold_s=args.end_hold, max_sign_s=args.max_sign)
    holistic = kp.create_holistic(Path(args.mediapipe_model))
    recs, last_ms, quit_ = [], -1, False
    fps, t_prev = 0.0, time.perf_counter()
    try:
        for im, t in frames:
            stamp = max(int(round(t * 1000)), last_ms + 1)    # Holistic VIDEO cần timestamp tăng dần
            last_ms = stamp
            crop = kp.center_square(im)
            result = kp.detect(holistic, crop, stamp)
            vec = kp.extract_keypoints(result)
            payload = cv2.resize(crop, (160, 160)) if sink.save_dir else None
            out = seg.push(t, vec, payload)
            if out is not None and (rec := sink(out, source)) is not None:
                recs.append(rec)
            if show:
                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3) if fps else 1 / max(now - t_prev, 1e-3)
                t_prev = now
                cv2.imshow("VSign - nhan dien truc tiep", render(crop, result, seg, sink.history, fps, ov))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    quit_ = True
                    break
        if not quit_:
            out = seg.flush()
            if out is not None and (rec := sink(out, source)) is not None:
                recs.append(rec)
    finally:
        holistic.close()
    return recs, quit_


def webcam_frames(index: int):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Không mở được camera {index}. Cấp quyền Camera cho ứng dụng đang chạy script (Terminal, iTerm, "
                 "VS Code, Claude…) ở System Settings → Privacy & Security → Camera, mở lại ứng dụng đó rồi chạy lại; "
                 "hoặc thử --camera 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    t0 = time.monotonic()
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                print("Mất tín hiệu camera.")
                return
            yield im, time.monotonic() - t0
    finally:
        cap.release()


READ_ERRORS = (ValueError, zipfile.BadZipFile)      # file không đọc được: bỏ qua, chạy tiếp file khác


def file_row(path: Path, recs: list[dict]) -> dict:
    """Một dòng kết quả cho một file: nhãn đúng (từ tên file) và dự đoán của đoạn dài nhất cắt được trong file."""
    main = max(recs, key=lambda r: r["sign_s"][1] - r["sign_s"][0]) if recs else None
    return {"file": path.name, "truth": true_label(path), "n_seg": len(recs),
            "pred": main["top"][0]["label"] if main else None, "p": main["top"][0]["p"] if main else 0.0,
            "top3": [t["label"] for t in main["top"]] if main else [], "sure": bool(main and main["sure"])}


def concat_frames(paths: list[Path], spans: list[tuple[Path, float, float]]):
    """Nối các file thành một luồng (khung, t) liên tục; ghi (file, bắt đầu, kết thúc) trên trục thời gian chung
    vào spans khi đọc xong mỗi file."""
    off = 0.0
    for p in paths:
        print(f"--- {p.name} (từ {off:.2f}s)")
        last = None
        try:
            for im, t in file_frames(p):
                last = t
                yield im, off + t
        except READ_ERRORS as e:
            print(f"   bỏ qua: {e}")
        if last is not None:
            spans.append((p, off, off + last))
            off += last + 1 / 30


def print_score(rows: list[dict], min_conf: float) -> None:
    scored = [r for r in rows if r["truth"]]
    if not scored:
        return
    n = len(scored)
    top1 = sum(r["pred"] == r["truth"] for r in scored)
    top3 = sum(r["truth"] in r["top3"] for r in scored)
    none = sum(r["n_seg"] == 0 for r in scored)
    multi = sum(r["n_seg"] > 1 for r in scored)
    sure = [r for r in scored if r["sure"]]
    print(f"\nTổng {n} file: top-1 {top1}/{n} = {top1 / n:.1%}, top-3 {top3}/{n} = {top3 / n:.1%}; "
          f"không cắt được {none}, nhiều hơn 1 đoạn {multi}.")
    if sure:
        ok = sum(r["pred"] == r["truth"] for r in sure)
        print(f"Chắc chắn (≥ {min_conf:.0%}): {len(sure)}/{n} file, đúng {ok}/{len(sure)} = {ok / len(sure):.1%}.")
    wrong = [r for r in scored if r["pred"] != r["truth"]]
    if wrong:
        print("Sai: " + "; ".join(f"{Path(r['file']).stem} → {r['pred']} ({r['p']:.0%})" for r in wrong))


def evaluate(paths: list[Path], sink: Sink, args) -> None:
    ov = Overlay() if args.show else None
    rows = []
    if args.concat:          # nối các file thành một luồng liên tục (một Holistic, một bộ cắt)
        spans: list[tuple[Path, float, float]] = []
        recs, _ = run_stream(concat_frames(paths, spans), sink, args, args.show, "concat", ov=ov)
        print(f"\n{len(recs)} ký hiệu cắt được từ {len(spans)} file nối liền.")
        for p, a, b in spans:          # gán mỗi đoạn cho file chứa điểm giữa của nó
            rows.append(file_row(p, [r for r in recs if a <= (r["sign_s"][0] + r["sign_s"][1]) / 2 <= b]))
    else:
        for i, p in enumerate(paths, 1):
            print(f"[{i}/{len(paths)}] {p.name}")
            try:
                recs, quit_ = run_stream(file_frames(p), sink, args, args.show, p.name, ov=ov)
            except READ_ERRORS as e:
                print(f"   bỏ qua: {e}")
                continue
            rows.append(file_row(p, recs))
            if not recs:
                print("   (không cắt được ký hiệu nào)")
            elif rows[-1]["truth"]:
                print(f"   đúng: {rows[-1]['truth']} → {'ĐÚNG' if rows[-1]['pred'] == rows[-1]['truth'] else 'SAI'}"
                      + (f"  ({len(recs)} đoạn, lấy đoạn dài nhất)" if len(recs) > 1 else ""))
            if quit_:
                break
    print_score(rows, sink.min_conf)
    if args.report:
        Path(args.report).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def add_recognition_args(p: argparse.ArgumentParser) -> None:
    """Tham số chung cho infer_live.py và demo_server.py: mô hình, ngưỡng, bộ cắt."""
    p.add_argument("--run", default=str(DEFAULT_RUN), help="thư mục run có model.tflite + config.json")
    p.add_argument("--ensemble", nargs="+", metavar="RUN_GLOB",
                   help="nhiều run (đường dẫn hoặc mẫu glob), trung bình xác suất; thay cho --run")
    p.add_argument("--min-conf", type=float, default=0.6,
                   help="độ tin cậy top-1 dưới mức này thì báo 'không chắc' và không gửi lên MQTT")
    p.add_argument("--no-gate", action="store_true",
                   help="không loại đoạn không thấy tay / cổ tay không rõ / quá dài (segment.reject_reason)")
    p.add_argument("--end-hold", type=float, default=0.7,
                   help="giây cổ tay ở tư thế nghỉ để coi là hết ký hiệu (nhỏ: nhanh hơn nhưng dễ cắt đôi ký hiệu)")
    p.add_argument("--max-sign", type=float, default=6.0, help="ký hiệu dài hơn (giây) thì cắt cưỡng bức")
    p.add_argument("--topic", default="sign/prediction", help="topic MQTT nhận kết quả")
    p.add_argument("--mediapipe-model", default=str(kp.DEFAULT_MODEL_PATH))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Nhận diện ký hiệu trực tiếp (webcam) hoặc trên file video/zip.")
    add_recognition_args(p)
    p.add_argument("--camera", type=int, default=0, help="chỉ số webcam (MacBook: 0)")
    p.add_argument("--video", nargs="+", metavar="PATH",
                   help="chạy trên file video, zip web app (có video.webm) hoặc thư mục chứa chúng thay vì webcam")
    p.add_argument("--concat", action="store_true", help="với --video: nối các file thành một luồng liên tục")
    p.add_argument("--show", action="store_true", help="với --video: hiện cửa sổ như khi dùng webcam")
    p.add_argument("--publish-unsure", action="store_true", help="với --mqtt: gửi cả kết quả không chắc")
    p.add_argument("--save", action="store_true", help="ghi mỗi ký hiệu (.npy 30×1662, .json, ảnh 30 khung) vào data/live_log/")
    p.add_argument("--save-dir", help="như --save nhưng ghi vào thư mục này")
    p.add_argument("--report", help="với --video: ghi kết quả từng file ra JSON")
    p.add_argument("--mqtt", metavar="HOST[:PORT]", help="publish mỗi kết quả lên MQTT (cần paho-mqtt)")
    args = p.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)    # in kết quả ngay cả khi output đi qua pipe (| grep, | tee)

    predictor = Predictor(resolve_runs(args))
    print(f"Mô hình: {predictor.describe()}")
    save_dir = None
    if args.save or args.save_dir:
        save_dir = new_log_dir(Path(args.save_dir) if args.save_dir else None)
    sink = Sink(predictor, min_conf=args.min_conf, no_gate=args.no_gate, publish_unsure=args.publish_unsure,
                topic=args.topic, save_dir=save_dir, mqtt=connect_mqtt(args.mqtt) if args.mqtt else None)
    if args.video:
        paths = expand_inputs(args.video)
        if not paths:
            sys.exit("Không thấy file video/zip nào.")
        evaluate(paths, sink, args)
    else:
        print("Mở webcam… Hạ hai tay xuống, chờ 'Sẵn sàng', làm ký hiệu rồi hạ tay về. Q / ESC để thoát.")
        run_stream(webcam_frames(args.camera), sink, args, True, f"camera{args.camera}", ov=Overlay())
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
