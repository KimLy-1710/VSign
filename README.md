# VSign

**Real-time Vietnamese Sign Language recognition with IoT.**

VSign films a person signing with a webcam, recognizes the sign with MediaPipe Holistic and a Transformer model, and sends the result over MQTT to an ESP32 device. The device shows a full Vietnamese sentence for the sign on an OLED screen, signals it with an LED and a buzzer, and raises an alarm (buzzer, LED, email) on the emergency signs *Cứu* and *Giúp*. The goal is to help deaf and hearing people communicate more easily.

> Course project for CE340 (University of Information Technology, VNU-HCM).

## How it works

```
Webcam / browser ──► MediaPipe Holistic ──► sign segmentation ──► Transformer ──► Mosquitto ──► ESP32 (OLED, LED, buzzer, email)
(infer_live.py or    (1662 numbers/frame)   + non-sign filter     (TFLite)        sign/prediction └► Node-RED / web demo
 demo_server.py)                            (segment.py)          ≥ 60% only      vsign/alert ◄──┘  (alarm, acknowledgement)
```

1. **Laptop** (`infer_live.py`, or `demo_server.py` behind a web page): crops the camera frame to a center square, runs MediaPipe Holistic, cuts each sign from the wrist movement, drops segments that are not signs, classifies the 30 frames, and publishes sure results (≥ 60%) to `sign/prediction`.
2. **ESP32 device**: shows a polite sentence for the sign (with accents) on a 1.3" 128×64 OLED; *Cứu* / *Giúp* raise an alarm, published on `vsign/alert` and emailed over Gmail.
3. **Node-RED dashboard / web demo**: show the alarm and device state and acknowledge the alarm (`vsign/alert/ack`).

## Status

| Part | Status |
|---|---|
| Keypoint extraction (`keypoints.py`) | ✅ Done |
| Webcam data collection tool (`collect_data.py`) | ✅ Done |
| ViSignLanguage-Video preprocessing (`prepare_visl.py`) | ✅ Done: 973 samples for 30 signs |
| Training pipeline (`train.py`, `features.py`) | ✅ Done: LSTM / GRU / Transformer, TFLite export |
| Remote collection web app (`webapp/`, `import_web_takes.py`) | ✅ Deployed on Vercel |
| Self-recorded data (2 signers × 2 sessions) | ✅ 298 takes imported (see `docs/ket_qua_training.md`) |
| Trained model (≥ 85% on session-2 test) | ✅ Transformer + `upper_xy`: 85.7% (85.5% ± 2.0 over 5 seeds) |
| Live recognition with segmentation and non-sign filter (`infer_live.py`, `segment.py`) | ✅ Done |
| ESP32 firmware with emergency alarm and email, web demo | ✅ Done, tested on the hardware |
| Node-RED alarm flow | ✅ Built, not tested in a running Node-RED yet |
| Node-RED full dashboard (confidence chart, history) | 🚧 Not built: the flow shows only the latest sign and an alarm log |

## Vocabulary

There are 30 everyday signs, listed in [`labels.json`](labels.json):

Chào, Cảm ơn, Đồng ý, Mời vào, Giúp, Xin phép, Tôi, Họ, Đâu, Ăn, Uống, Đi, Chạy, Nghe, Nhìn, Nói, Biết, Nhớ, Mua, Nghỉ ngơi, Thức dậy, Chậm lại, Nhà, Trường học, Bệnh viện, Hôm nay, Trưa, Chiều, Cứu, Khóc

## Features

Each frame becomes a vector of **1662** numbers, always in this order:

| Part | Points | Values |
|---|---|---|
| Pose | 33 × (x, y, z, visibility) | 132 |
| Face | 468 × (x, y, z) | 1404 |
| Left hand | 21 × (x, y, z) | 63 |
| Right hand | 21 × (x, y, z) | 63 |

A part that isn't detected is filled with zeros. One sample is a `.npy` file of shape **(30, 1662)**: one whole sign, from the rest pose before it to the rest pose after it, resampled in time to 30 frames.

- **ViSL** (`prepare_visl.py`): each clip is a whole rest-to-rest sign; all its clean frames are resampled to 30 (nearest frame).
- **Web app takes with a video clip** (`import_web_takes.py`): the sign is found as the span where a wrist, measured relative to the shoulders in the same frame, leaves its rest position by more than 0.3 shoulder widths for at least 0.1 s (movement that ends before the frame turns red, such as adjusting the hands during the countdown, is ignored), and a window is placed around it so the sign fills about 22–23 of the 30 frames, with about 3 rest frames before and 4 after (the median in ViSL), then resampled to 30. Signers who sign slowly or start late still give a whole sign.
- **Older takes without video** (`collect_data.py`, web app before version 3): 30 frames at 12 FPS from a fixed 2.5 s window.

> At inference time, the camera node must process frames the same way: center-square crop, un-mirrored frame, MediaPipe Holistic, then **segment each sign** (wrists leave the rest pose, then return to it), place the window around it the same way, and resample that span to 30 frames. A fixed 2.5 s sliding window would not match the training data. The segmentation code and its constants (`REST_DEPTH`, `ACTIVE_SW`, `LEAD_FRAMES`, `TAIL_FRAMES`) live in `segment.py`, shared by `import_web_takes.py` and `infer_live.py` (`LiveSegmenter` for a continuous stream).

## Setup

Requires Python 3.10+ and a webcam.

```bash
pip install -r requirements.txt
```

This installs MediaPipe, TensorFlow (pinned to 2.21.0, used to run `model.tflite` in `infer_live.py` and `demo_server.py`) and paho-mqtt. Training needs `requirements-train.txt` on top (scikit-learn, matplotlib). The MediaPipe model (`models/holistic_landmarker.task`) is downloaded automatically the first time it's needed.

## Usage

### Record your own data

```bash
python collect_data.py --signer tran --session 1   # session 1: 3 takes per sign (train/validation)
python collect_data.py --signer tran --session 2   # session 2, on another day: 2 takes per sign (test)
python collect_data.py --signer tran --session 1 --start 7   # start from sign #7
python collect_data.py --summary                    # check what has been recorded
```

Keys in the recording window:

| Key | Action |
|---|---|
| `SPACE` | Start / pause recording the current sign |
| `N` / `P` | Next / previous sign |
| `D` | Delete the last saved take |
| `C` | Switch camera |
| `Q` / `ESC` | Quit |

Output goes to `data/raw/<id>_<slug>/` and each take is logged in `data/manifest.csv`.

### Record remotely with the web app

Members who are far apart can record in the browser: each take is uploaded straight to a shared Google Drive folder, then imported on the training machine with the same MediaPipe pipeline. Setup and member instructions: [`webapp/README.md`](webapp/README.md).

```bash
python import_web_takes.py --src "<synced Drive folder>"   # zip per take → data/raw + data/manifest.csv
```

### Preprocess ViSignLanguage-Video

Download `dataset.zip` from [ViSignLanguage-Video on Hugging Face](https://huggingface.co/datasets/star092304/ViSignLanguage-Video) (CC-BY-4.0) into `data/external/visl_download/`, then run:

```bash
python prepare_visl.py --zip data/external/visl_download/dataset.zip   # safe to re-run; skips finished videos
python prepare_visl.py --report                                         # per-class statistics
```

The script drops corrupted single-color frames, merges duplicate videos, extracts keypoints, resamples each video to 30 frames, and rejects samples where hands or body are rarely visible. Output goes to `data/external/visl_keypoints/`.

### Train the models

```bash
pip install -r requirements-train.txt
python train.py --model lstm --features pose_hands   # one experiment
python train.py --all                                # 3 models × 3 feature sets = 9 experiments
```

`train.py` reads ViSL keypoints from `data/external/visl_keypoints/` and your recordings from `data/manifest.csv`.

- **Test set:** session 2 recordings, which are never seen during training. Until those exist, 15% of ViSL is held out instead, and a warning is printed.
- **Validation set:** 15% of the remaining data (ViSL + session 1), split per sign.
- **Feature sets:** `full` (1662 numbers), `pose_hands` (258, no face), or `upper_xy` (130: x, y of upper-body pose points and both hands; drops z, visibility and hips/legs).
- **Normalization:** keypoints are centered on the shoulders and scaled by shoulder width.
- **Augmentation:** time stretch, scale, shift, small rotation, noise, and mirroring (`pose_hands` and `upper_xy`).

Each run is saved to `runs/<time>_<model>_<features>/`: `model.keras`, `model.tflite`, `config.json`, `metrics.json`, `confusion_matrix.png`, and `classification_report.txt`. All runs are compared in `runs/results.csv`. Test scores come from the TFLite model: `test_accuracy` is top-1, `test_top3` counts a sample as correct when the true sign is among the 3 most likely. An existing `results.csv` keeps its columns, so start a new `--runs-dir` (or move the old file) to get the `test_top3` column there; `metrics.json` always has it.

> The inference service must call `features.preprocess(seq, config["features"])` on each (30, 1662) sequence before the model, exactly as in training.

### Test the model live

`infer_live.py` runs the whole pipeline on the webcam: center-square crop, MediaPipe Holistic on the un-mirrored frame, sign segmentation (`segment.LiveSegmenter`), `features.preprocess`, then `model.tflite`. Each sign shows the top-3 labels with confidence; below `--min-conf` (default 60%) it is shown as "not sure".

```bash
.venv/bin/python infer_live.py                      # webcam 0, default model (Transformer + upper_xy)
.venv/bin/python infer_live.py --save               # also log each sign to data/live_log/<time>/ (.npy 30×1662, .json, 30-frame image)
.venv/bin/python infer_live.py --ensemble "runs/seeds/s*/*_transformer_upper_xy"   # average several runs
.venv/bin/python infer_live.py --run runs/<other run>                               # another model
```

How to sign in front of the camera: keep both shoulders in view and both hands down (rest pose) until the screen says *Sẵn sàng* (ready), sign, then lower your hands and hold the rest pose for about 1 s. The rest position is learned from your recent rest frames, so a sign starts when a wrist leaves it by more than `ACTIVE_SW` shoulder widths and ends when it comes back (`--end-hold` seconds). `Q` / `ESC` quits.

To check the pipeline repeatably, run it on video files or web app zips (`video.webm` inside) instead of the webcam. Files named like web app takes are scored against their label:

```bash
.venv/bin/python infer_live.py --video data/drive_check/trongnhan/buoi2           # one stream per clip, prints top-1/top-3 accuracy
.venv/bin/python infer_live.py --video data/drive_check/trongnhan/buoi2 --concat  # all clips as one continuous stream
.venv/bin/python infer_live.py --video my_clip.mp4 --show                         # with the preview window
```

On the 119 session-2 test clips (`data/drive_check/*/buoi2`), this live pipeline cuts exactly one sign per clip and scores 85.7% top-1 / 93.3% top-3 with the default model (86.6% / 96.6% with the 5-seed ensemble). `train.py` gets the same top-1 on the imported test set (102/119) but 94.1% top-3 (112/119): the two differ on one clip, `baotran_s2_09_dau_…103503-226`, which is wrong at top-1 either way. The live segmenter places the 30-frame window slightly differently from `import_web_takes.py` (rest pose from the latest frames instead of the whole clip), and that moves the true label from second place out of the top 3. Played back as one continuous stream per signer, it finds 59/59 and 60/60 signs.

**Ignoring movement that is not a sign.** The model always picks one of the 30 signs, even when nobody is signing. When the hands are out of frame or only the face is visible, MediaPipe still *guesses* where the shoulders and wrists are, the guesses jitter, and the segmenter takes that for a sign (live logs showed 80–90% confidence for segments with no hand in any frame). So before the model runs, `segment.reject_reason` drops a segment when a hand is seen in fewer than 40% of its sign frames, when the median wrist visibility is below 0.6, when it was force-cut for being longer than `--max-sign`, or when the sign part is shorter than 0.6 s (the shortest real sign is 0.76 s; a 0.3 s twitch came out as *Mua* 93% live). On the 323 segments cut from real takes in `data/drive_check`, the lowest values are 48% and 0.87 and none is force-cut, so no real sign is dropped; of the 12 segments logged while not signing, 11 were dropped (9 with no hand in any frame, 4 force-cut, some both) and the 12th, with the hands in view, came out at 40% confidence, below the MQTT threshold, so none reached the ESP32. Dropped segments are printed as `bỏ qua …` and never published. `--no-gate` turns this off.

`--mqtt HOST[:PORT]` (needs `pip install paho-mqtt`) also publishes each result to `sign/prediction` as JSON: `label`, `text`, `confidence`, `sure`, `timestamp`, `top3`. Only sure results (top-1 ≥ `--min-conf`, default 60%) are published; `--publish-unsure` sends the rest too. The threshold trades signs sent for fewer wrong or junk results reaching the ESP32. On the 119 session-2 test clips:

| `--min-conf` | Real signs sent | Right among those sent |
|---|---|---|
| 50% | 96.6% | 87.8% |
| **60% (default)** | **92.4%** | **90.9%** |
| 80% | 85.7% | 92.2% |
| 85% | 83.2% | 91.9% |
| 90% | 78.2% | 93.5% |

Junk segments in live use often scored 70–81%, so a higher threshold such as `--min-conf 0.85` blocks more of them, at the cost of more real signs having to be signed again.

### Web demo

`demo_server.py` runs the same pipeline behind a web page (`demo/`), for presenting the whole system. The browser only captures the camera: it crops the center square (not mirrored), sends each frame as a JPEG, and draws what comes back. The server runs MediaPipe Holistic, `LiveSegmenter` and the model exactly like `infer_live.py`, so results are the same. The page shows the skeleton, the rest/signing state with the activity bar, and the pipeline from camera to ESP32 lighting up step by step. The recognized sign is shown only on the ESP32's OLED: the server publishes each result to `sign/prediction` and sends the browser just a count of signs sent (the terminal still prints each result). The page also shows whether the ESP32 is online and the alarm state, sounds a siren in the browser during an alarm, and its *Xác nhận báo động* button acknowledges the alarm on the device (it replaces the Node-RED dashboard for the demo). It needs nothing beyond `requirements.txt` (the web server is Python's standard `http.server`).

```bash
.venv/bin/python demo_server.py                  # then open http://localhost:8000 in Chrome or Safari
.venv/bin/python demo_server.py --no-mqtt        # recognition only
.venv/bin/python demo_server.py --mqtt 192.168.1.5 --ensemble "runs/seeds/s*/*_transformer_upper_xy"
```

Browsers allow the camera only on `localhost` or HTTPS, so open the page on the laptop running the server.

### ESP32 device and emergency alarm

The firmware in `firmware/` (PlatformIO) subscribes to `sign/prediction` and shows each sign on the OLED with a short beep and LED flash. The model only recognizes single words, so the device turns each one into a full, polite sentence from `firmware/include/phrases.h` (for example *Cảm ơn* → "Xin cảm ơn bạn rất nhiều!", *Bệnh viện* → "Giúp tôi đến bệnh viện."), word-wrapped over up to three lines, with the recognized word and confidence in a bar at the bottom. When the model is not sure, the screen asks "Có phải là: …?" instead of showing a sentence. Edit the table to change the sentences (about 15 characters per line, 3 lines). Copy `firmware/include/secrets.example.h` to `secrets.h`, fill in the WiFi and the laptop's LAN IP, then:

```bash
cd firmware && pio run -t upload && pio device monitor     # hardware check first: pio run -e hwtest -t upload
```

**Emergency alarm.** When the sign is *Cứu* or *Giúp* (`EMERGENCY_LABELS` in `firmware/include/config.h`), the model is sure and its confidence is at least `ALERT_MIN_CONF` (60%), the device raises an alarm: the LED blinks fast, the buzzer sounds continuously, the screen flashes *BÁO ĐỘNG*, and an alert goes to Node-RED. It lasts until someone acknowledges it, with a short press of the **BOOT** button on the board or *Xác nhận* on the dashboard. After `ALERT_SILENCE_MS` (5 minutes) without an acknowledgement the buzzer stops and the LED switches from fast blinking to a short flash every second until someone acknowledges. Holding BOOT for 2 s raises an SOS alarm by hand. If an alarm is already running, or the model raises one during the hold, holding keeps it going and restarts the 5 minutes; it never turns the alarm off. An alarm that starts while BOOT is already down is not acknowledged by releasing that press, only by a new short press. The firmware runs the hardware and the alarm in their own FreeRTOS task, so the alarm keeps sounding while WiFi or the broker is reconnecting. Set `BUZZER_PASSIVE 1` if your buzzer only sounds with the 2 kHz pulse in `hwtest`; you then get a two-tone siren.

| Topic | Direction | Payload |
|---|---|---|
| `sign/prediction` | laptop → ESP32, Node-RED | `label`, `text`, `confidence`, `sure`, … |
| `vsign/alert` | ESP32 → Node-RED, retained | `device`, `state` (`idle` / `active` / `silenced`), `event` (`boot`, `sync`, `triggered`, `repeat`, `held`, `silenced`, `ack`), `label`, `text`, `source` (`sign` / `button`), `confidence`, `count`, `active_s`, `by` |
| `vsign/alert/ack` | Node-RED → ESP32, **not retained** | `{"by": "dashboard"}` |
| `vsign/device/<id>/status` | ESP32 → Node-RED, retained, Last Will | `online` / `offline` |

**Email to family members.** The ESP32 can also email the alarm itself, over SMTP with TLS to Gmail (`smtp.gmail.com:465`, checked against the Google Trust Services roots in `firmware/include/mail_ca.h`). It does not go through the laptop, so the SOS button still sends mail when the laptop is off. It sends one mail when an alarm starts, one when someone acknowledges it, and one if nobody does within 5 minutes. A repeated sign during the same alarm does not send another mail. Mail runs in its own FreeRTOS task, retries up to 4 times, and waits for WiFi and the NTP clock (needed to check the TLS certificate and to date the mail). To turn it on:

1. Create a separate Gmail account for the device (not a personal one: its password is stored on the ESP32).
2. Turn on 2-Step Verification for that account, then create an app password at <https://myaccount.google.com/apppasswords>.
3. In `firmware/include/secrets.h`, uncomment `MAIL_FROM`, `MAIL_APP_PASSWORD` and `MAIL_TO` (one or more addresses, comma-separated) and fill them in, then upload the firmware again. The serial log shows each mail as `[MAIL] đã gửi …`.

**Node-RED.** Install the dashboard (`node-red-dashboard` in *Manage palette*), then import `nodered/vsign_alert_flow.json` (*Menu → Import*). It connects to Mosquitto on `localhost:1883`. Open `http://localhost:1880/ui` to see the alarm state, the device's online status, the latest sign and an alert log. When an alarm starts, a dialog appears, and its *Xác nhận* button acknowledges the alarm on the device.

**Broker.** Install Mosquitto (`brew install mosquitto`) and start it with the project config, which accepts the ESP32 from the LAN without a password (use it only on a trusted network):

```bash
/opt/homebrew/opt/mosquitto/sbin/mosquitto -c mosquitto.conf -v
```

To try the alarm without signing:

```bash
mosquitto_pub -h localhost -t sign/prediction -m '{"label":"cuu","text":"Cứu","confidence":0.92,"sure":true}'
mosquitto_pub -h localhost -t vsign/alert/ack -m '{"by":"dashboard"}'
```

## Project structure

```
VSign/
├── layout.py          # Keypoint vector layout: sizes, slices, landmark indices (single source of truth)
├── keypoints.py       # MediaPipe Holistic feature extraction (shared by all tools)
├── dataio.py          # Labels and CSV manifests/logs, shared data-quality thresholds
├── collect_data.py    # Webcam recording tool
├── prepare_visl.py    # ViSignLanguage-Video → keypoints
├── import_web_takes.py # Web app takes (zip on Drive) → keypoints
├── segment.py         # Sign segmentation (wrists leave / return to rest), offline and live
├── infer_live.py      # Live recognition from the webcam (or video files) for testing the model
├── demo_server.py     # Web demo server: same pipeline as infer_live.py, MQTT to the ESP32
├── demo/              # Web demo page (camera, skeleton, signs sent/skipped, IoT panel, alarm acknowledgement)
├── firmware/          # ESP32 firmware (PlatformIO): display, emergency alarm, alarm email, hardware test
├── nodered/           # Node-RED flow: alarm dashboard and acknowledgement
├── vercel.json        # Vercel deploy config for webapp/
├── webapp/            # Browser collection tool + Apps Script upload endpoint (deployed on Vercel)
├── features.py        # Normalization, feature sets, augmentation (training + inference)
├── train.py           # Train / compare LSTM, GRU, Transformer; export TFLite
├── labels.json        # The 30 signs
├── requirements.txt
├── requirements-train.txt
├── data/              # Not in git (datasets and keypoints)
├── models/            # Not in git (downloaded automatically)
└── runs/              # Not in git (training results)
```

## Tech stack

MediaPipe Holistic · TensorFlow / TFLite · Eclipse Mosquitto (MQTT) · paho-mqtt · ESP32 (Arduino, PubSubClient, U8g2) · Node-RED
