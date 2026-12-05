"""Web demo luồng suy luận: trình duyệt quay camera, server Python nhận diện, kết quả đi tiếp tới ESP32 qua MQTT.

    Trình duyệt (demo/)                    demo_server.py                              Mosquitto ── ESP32 (OLED)
    camera → cắt vuông giữa → JPEG ──POST /api/frame──► Holistic → LiveSegmenter → TFLite ──► sign/prediction
    vẽ khung xương, trạng thái     ◄──── JSON ──────────┘                                ◄── vsign/alert, status
    nút "Xác nhận báo động" ──────POST /api/ack──────────────────────────────────────────► vsign/alert/ack

Kết quả nhận diện chỉ đi lên MQTT và hiện trên OLED của ESP32; trang web không nhận nội dung kết quả, chỉ biết đã gửi
thêm một ký hiệu (để sơ đồ luồng sáng lên) hay vừa bỏ qua một đoạn và vì sao (để nhắc người ký). Chỉ kết quả chắc chắn
(≥ --min-conf) của đoạn đúng là ký hiệu (segment.reject_reason) mới được gửi. Terminal vẫn in từng kết quả.

Xử lý từng khung giống hệt infer_live.py (và lúc tạo dữ liệu train): khung CHƯA lật gương, cắt vuông giữa,
MediaPipe Holistic Python, segment.LiveSegmenter, features.preprocess, model.tflite. Trình duyệt chỉ lấy hình và hiển
thị, nên kết quả trên web và trên infer_live.py là như nhau. Server dùng thư viện chuẩn (http.server), không cần
cài thêm gì ngoài requirements.txt.

Cách dùng:
    python demo_server.py                        # http://localhost:8000, MQTT localhost:1883
    python demo_server.py --mqtt 192.168.1.5     # broker ở máy khác
    python demo_server.py --no-mqtt              # chỉ nhận diện, không gửi đi đâu
    python demo_server.py --ensemble "runs/seeds/s*/*_transformer_upper_xy"
Mở trang bằng http://localhost:<port> (trình duyệt chỉ cho dùng camera trên localhost hoặc HTTPS).
"""
from __future__ import annotations

import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import json
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

import keypoints as kp
from infer_live import DEFAULT_RUN, Predictor, Sink, resolve_runs
from segment import ACTIVE_SW, LiveSegmenter

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "demo"
MAX_FRAME_BYTES = 4 * 1024 * 1024
TOPIC_ALERT, TOPIC_ACK, TOPIC_STATUS = "vsign/alert", "vsign/alert/ack", "vsign/device/+/status"


# ---------------------------------------------------------------- MQTT (ESP32)

class Iot:
    """Kết nối broker: publish kết quả (qua Sink), theo dõi trạng thái báo động và thiết bị, gửi xác nhận."""

    def __init__(self, broker: str | None):
        self.broker = broker
        self.connected = False
        self.alert: dict | None = None            # bản tin vsign/alert mới nhất (retained)
        self.alert_at: str | None = None
        self.devices: dict[str, dict] = {}        # id → {"status": "online"/"offline", "at": ...}
        self.events: deque[dict] = deque(maxlen=30)
        self.lock = threading.Lock()
        self.client = None
        if not broker:
            return
        import paho.mqtt.client as mqtt
        host, _, port = broker.partition(":")
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"vsign-demo-{os.getpid()}")
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(1, 10)
        self.client.connect_async(host, int(port or 1883))   # broker chưa chạy thì tự thử lại, server vẫn lên
        self.client.loop_start()

    def _on_connect(self, client, userdata, flags, reason, props=None):
        if reason.is_failure:
            print(f"[MQTT] broker từ chối: {reason}")
            return
        self.connected = True
        print(f"[MQTT] đã nối {self.broker}")
        client.subscribe([(TOPIC_ALERT, 1), (TOPIC_STATUS, 1)])

    def _on_disconnect(self, client, userdata, flags, reason, props=None):
        if self.connected:
            print(f"[MQTT] mất kết nối ({reason}), đang thử lại…")
        self.connected = False

    def _on_message(self, client, userdata, msg):
        now = datetime.now().isoformat(timespec="seconds")
        text = msg.payload.decode("utf-8", "replace")
        with self.lock:
            if msg.topic == TOPIC_ALERT:
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    return
                self.alert, self.alert_at = data, now
                if not msg.retain:                 # bản retained lúc mới nối là trạng thái cũ, không phải sự kiện mới
                    self.events.append({"at": now, **data})
            elif msg.topic.endswith("/status"):
                dev = msg.topic.split("/")[2]
                self.devices[dev] = {"status": text, "at": now}

    def ack(self) -> bool:
        if not (self.client and self.connected):
            return False
        self.client.publish(TOPIC_ACK, json.dumps({"by": "web"}), qos=1)   # không retained: chỉ xác nhận báo động hiện tại
        return True

    def snapshot(self) -> dict:
        with self.lock:
            return {"enabled": bool(self.client), "broker": self.broker, "connected": self.connected,
                    "alert": self.alert, "alert_at": self.alert_at, "devices": dict(self.devices),
                    "events": list(self.events)[-10:]}


# ---------------------------------------------------------------- nhận diện

def landmarks_json(result) -> dict:
    """Toạ độ chuẩn hoá (theo khung vuông) để trình duyệt vẽ khung xương; mặt chỉ lấy 1/6 số điểm."""
    def pts(lms, step=1, vis=False):
        if not lms:
            return None
        return [[round(l.x, 4), round(l.y, 4)] + ([round(l.visibility or 0, 2)] if vis else []) for l in lms[::step]]
    return {"pose": pts(result.pose_landmarks, vis=True), "left": pts(result.left_hand_landmarks),
            "right": pts(result.right_hand_landmarks), "face": pts((result.face_landmarks or [])[:kp.N_FACE], 6)}


class Engine:
    """Một phiên camera: Holistic (chế độ VIDEO, timestamp tăng dần) + bộ cắt ký hiệu. Một khung xử lý một lúc."""

    def __init__(self, predictor: Predictor, sink: Sink, args):
        self.pred, self.sink, self.args = predictor, sink, args
        self.lock = threading.Lock()
        self.holistic = None
        self.seg: LiveSegmenter | None = None
        self.session = 0
        self.last_ms = -1
        self.frames = 0

    def counts(self) -> dict:
        """Số ký hiệu đã gửi ESP32, số đoạn bỏ qua và lý do gần nhất (không có nội dung kết quả)."""
        return {"sent": self.sink.published, "skipped": self.sink.skipped, "last_skip": self.sink.last_skip}

    def start(self) -> int:
        with self.lock:
            if self.holistic is not None:
                self.holistic.close()
            self.holistic = kp.create_holistic(Path(self.args.mediapipe_model))
            self.seg = LiveSegmenter(end_hold_s=self.args.end_hold, max_sign_s=self.args.max_sign)
            self.session += 1
            self.last_ms, self.frames = -1, 0
            return self.session

    def stop(self) -> None:
        """Tắt camera giữa chừng một ký hiệu thì vẫn nhận diện phần đã làm (như hết video)."""
        with self.lock:
            if self.seg is not None:
                out = self.seg.flush()
                if out is not None:
                    self.sink(out, "web")
            if self.holistic is not None:
                self.holistic.close()
            self.holistic, self.seg = None, None

    def frame(self, session: int, t_ms: float, jpeg: bytes) -> dict:
        im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError("không giải mã được ảnh JPEG")
        with self.lock:
            if session != self.session or self.holistic is None:
                raise LookupError("phiên camera đã kết thúc, bấm Bắt đầu lại")
            t0 = time.perf_counter()
            stamp = max(int(round(t_ms)), self.last_ms + 1)    # Holistic VIDEO cần timestamp tăng dần
            self.last_ms = stamp
            crop = kp.center_square(im)                       # trình duyệt đã cắt vuông; giữ để chắc chắn
            result = kp.detect(self.holistic, crop, stamp)
            out = self.seg.push(stamp / 1000, kp.extract_keypoints(result))
            if out is not None:
                self.sink(out, "web")            # publish lên MQTT + in ra terminal
            self.frames += 1
            a = self.seg.last_activity
            return {"state": self.seg.state, "activity": None if np.isnan(a) else round(a, 3),
                    "threshold": ACTIVE_SW, "landmarks": landmarks_json(result), **self.counts(),
                    "proc_ms": round((time.perf_counter() - t0) * 1000, 1)}


# ---------------------------------------------------------------- HTTP

class App:
    def __init__(self, args):
        self.args = args
        self.predictor = Predictor(resolve_runs(args))
        print(f"Mô hình: {self.predictor.describe()}")
        sink_args = argparse.Namespace(min_conf=args.min_conf, save=args.save, save_dir=None, mqtt=None,
                                       topic=args.topic, no_gate=args.no_gate, publish_unsure=False)
        self.sink = Sink(self.predictor, sink_args)
        self.iot = Iot(None if args.no_mqtt else args.mqtt)
        self.sink.mqtt = self.iot.client                   # Sink publish kết quả bằng chính client này
        self.engine = Engine(self.predictor, self.sink, args)

    def info(self) -> dict:
        return {"model": self.predictor.describe(), "labels": [{"slug": s, "text": t} for s, t in self.predictor.labels],
                "min_conf": self.args.min_conf, "topic": self.args.topic, "emergency": ["cuu", "giup"]}

    def state(self) -> dict:
        return {"iot": self.iot.snapshot(), **self.engine.counts()}


def make_handler(app: App):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(WEB_DIR), **kw)

        def log_message(self, fmt, *a):          # bỏ log mỗi khung; chỉ in lỗi
            if not (a and str(a[1]).startswith(("2", "3"))):
                super().log_message(fmt, *a)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def _json(self, data, code=HTTPStatus.OK):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_FRAME_BYTES:
                raise ValueError("ảnh quá lớn")
            return self.rfile.read(n)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/info":
                return self._json(app.info())
            if path == "/api/state":
                return self._json(app.state())
            return super().do_GET()

        def do_POST(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path == "/api/frame":
                    body = self._body()
                    out = app.engine.frame(int(q["session"][0]), float(q["t"][0]), body)
                    out["iot"] = app.iot.snapshot()
                    return self._json(out)
                self._body()
                if u.path == "/api/start":
                    return self._json({"session": app.engine.start()})
                if u.path == "/api/stop":
                    app.engine.stop()
                    return self._json(app.engine.counts())
                if u.path == "/api/ack":
                    ok = app.iot.ack()
                    return self._json({"ok": ok, "error": None if ok else "chưa nối được MQTT broker"})
                return self._json({"error": "không có API này"}, HTTPStatus.NOT_FOUND)
            except LookupError as e:
                return self._json({"error": str(e)}, HTTPStatus.CONFLICT)
            except (ValueError, KeyError) as e:
                return self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)

    return Handler


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Web demo nhận diện ký hiệu + ESP32 qua MQTT.")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 để máy khác trong mạng mở được (camera cần HTTPS)")
    p.add_argument("--run", default=str(DEFAULT_RUN), help="thư mục run có model.tflite + config.json")
    p.add_argument("--ensemble", nargs="+", metavar="RUN_GLOB", help="nhiều run, trung bình xác suất")
    p.add_argument("--mqtt", default="localhost:1883", metavar="HOST[:PORT]", help="MQTT broker (mặc định localhost)")
    p.add_argument("--no-mqtt", action="store_true", help="không nối MQTT")
    p.add_argument("--topic", default="sign/prediction")
    p.add_argument("--min-conf", type=float, default=0.6, help="độ tin cậy top-1 dưới mức này thì không gửi ESP32")
    p.add_argument("--no-gate", action="store_true", help="không loại đoạn không thấy tay / cổ tay không rõ / quá dài")
    p.add_argument("--end-hold", type=float, default=0.7, help="giây cổ tay ở tư thế nghỉ để coi là hết ký hiệu")
    p.add_argument("--max-sign", type=float, default=6.0, help="ký hiệu dài hơn (giây) thì cắt cưỡng bức")
    p.add_argument("--save", action="store_true", help="ghi mỗi ký hiệu (.npy, .json) vào data/live_log/")
    p.add_argument("--mediapipe-model", default=str(kp.DEFAULT_MODEL_PATH))
    args = p.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)

    app = App(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"Mở http://localhost:{args.port}  (Ctrl+C để dừng)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.engine.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
