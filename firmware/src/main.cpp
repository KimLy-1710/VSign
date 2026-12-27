// VSign ESP32 - thiết bị hiển thị và báo động khẩn cấp.
//
// Nhận kết quả nhận diện từ infer_live.py (topic sign/prediction) và hiển thị chữ có dấu lên OLED.
// Ký hiệu khẩn cấp ("Cứu", "Giúp" - xem EMERGENCY_LABELS trong config.h) bật chế độ BÁO ĐỘNG:
// LED nháy nhanh, buzzer kêu liên tục, màn hình nhấp nháy, và gửi cảnh báo lên topic vsign/alert
// để Node-RED hiện thông báo. Báo động kéo dài tới khi được xác nhận bằng cách nhấn ngắn nút BOOT trên
// thiết bị hoặc nút "Xác nhận" trên dashboard (topic vsign/alert/ack). Giữ nút BOOT 2 s = SOS: bật báo động,
// hoặc duy trì nếu đang báo động (không bao giờ tắt).
//
// Hai luồng FreeRTOS:
//   - loop() (luồng mạng): WiFi, MQTT, tự kết nối lại. Có thể bị chặn vài giây khi nối lại broker.
//   - uiTask: nắm toàn bộ phần cứng (OLED, LED, buzzer, nút) và máy trạng thái báo động.
// Hai luồng nói chuyện qua hai hàng đợi, nên mất WiFi/broker KHÔNG làm chuông báo động bị ngắt quãng.
//
// Upload:  pio run -t upload && pio device monitor
#include <Arduino.h>
#include <ArduinoJson.h>
#include <PubSubClient.h>
#include <U8g2lib.h>
#include <WiFi.h>
#include <Wire.h>
#include <driver/gpio.h>

#include <time.h>

#include "app_secrets.h"
#include "config.h"
#include "mailer.h"
#include "phrases.h"

#if OLED_SH1106
U8G2_SH1106_128X64_NONAME_F_HW_I2C oled(U8G2_R0, U8X8_PIN_NONE, PIN_SCL, PIN_SDA);
#else
U8G2_SSD1306_128X64_NONAME_F_HW_I2C oled(U8G2_R0, U8X8_PIN_NONE, PIN_SCL, PIN_SDA);
#endif

WiFiClient net;
PubSubClient mqtt(net);

char deviceId[24];
char statusTopic[64];
volatile bool wifiUp = false;
volatile bool mqttUp = false;

// ---------------------------------------------------------------- hàng đợi giữa hai luồng

enum class EvType : uint8_t { Prediction, RemoteAck, NetUp };

struct Event {                 // luồng mạng -> uiTask
  EvType type;
  char label[24];
  char text[40];
  float conf;
  bool sure;
};

struct Outgoing {              // uiTask -> luồng mạng
  char topic[48];
  char payload[320];
  bool retain;
};

QueueHandle_t evQueue;
QueueHandle_t outQueue;

// ================================================================ uiTask: phần cứng + báo động

enum class Alarm : uint8_t { Idle, Active, Silenced };

struct {
  Alarm state = Alarm::Idle;
  char label[24] = "";
  char text[40] = "";
  char source[8] = "";         // "sign" (ký hiệu) | "button" (nút SOS)
  float conf = 0;
  uint16_t count = 0;          // số lần ký hiệu khẩn cấp xuất hiện trong lần báo động này
  uint32_t since = 0;          // lúc bắt đầu báo động
  uint32_t soundSince = 0;     // lúc chuông bắt đầu kêu (đặt lại khi ký hiệu lặp lại)
  time_t wallSince = 0;        // giờ thật (NTP) lúc bắt đầu, để ghi vào mail
} al;

struct {
  char text[40] = "";          // chữ mô hình gửi ("Cảm ơn")
  const char* phrase = nullptr;  // câu đầy đủ trong phrases.h ("Xin cảm ơn bạn rất nhiều!"), nullptr nếu không có
  float conf = 0;
  bool sure = true;
} last;                        // ký hiệu thường gần nhất

uint32_t beepUntil = 0, flashUntil = 0, noticeUntil = 0;
char notice1[24] = "", notice2[24] = "";

const char* alarmName(Alarm a) {
  switch (a) {
    case Alarm::Active: return "active";
    case Alarm::Silenced: return "silenced";
    default: return "idle";
  }
}

bool isEmergency(const char* label) {
  for (const char* e : EMERGENCY_LABELS)
    if (strcmp(label, e) == 0) return true;
  return false;
}

void showNotice(const char* l1, const char* l2, uint32_t ms) {
  strlcpy(notice1, l1, sizeof notice1);
  strlcpy(notice2, l2, sizeof notice2);
  noticeUntil = millis() + ms;
}

// event: boot | sync | triggered | repeat | held | silenced | ack ; by: button | dashboard | timeout
void publishAlert(const char* event, const char* by = "") {
  JsonDocument d;
  d["device"] = deviceId;
  d["state"] = alarmName(al.state);
  d["event"] = event;
  if (al.count) {              // có (hoặc vừa có) báo động
    d["label"] = al.label;
    d["text"] = al.text;
    d["source"] = al.source;
    d["confidence"] = roundf(al.conf * 1000) / 1000;
    d["count"] = al.count;
    d["active_s"] = (millis() - al.since) / 1000;
  }
  if (*by) d["by"] = by;
  d["uptime_s"] = millis() / 1000;

  Outgoing o{};
  strlcpy(o.topic, TOPIC_ALERT, sizeof o.topic);
  serializeJson(d, o.payload, sizeof o.payload);
  o.retain = true;
  if (xQueueSend(outQueue, &o, 0) != pdTRUE) Serial.println("[ALERT] hàng đợi gửi đầy, bỏ bản tin");
  Serial.printf("[ALERT] %s\n", o.payload);
}

// ---------------------------------------------------------------- mail báo động

// "23:25:58 ngày 05/12/2026", hoặc giờ hoạt động nếu chưa đồng bộ được NTP.
void wallTime(time_t t, char* buf, size_t len) {
  if (t > 1700000000) {
    struct tm tm;
    localtime_r(&t, &tm);
    strftime(buf, len, "%H:%M:%S ngày %d/%m/%Y", &tm);
  } else {
    snprintf(buf, len, "giây thứ %lu sau khi thiết bị bật (chưa đồng bộ giờ)", (unsigned long)(millis() / 1000));
  }
}

// kind: triggered | ack | silenced
void mailAlarm(const char* kind, const char* by = "") {
  if (!mailerEnabled()) return;
  char when[64], subject[96], body[768], cause[160];
  wallTime(al.wallSince, when, sizeof when);
  const char* phrase = phraseFor(al.label);
  if (strcmp(al.source, "button") == 0) snprintf(cause, sizeof cause, "người dùng giữ nút SOS trên thiết bị");
  else if (phrase)
    snprintf(cause, sizeof cause, "người dùng ra ký hiệu \"%s\" - nghĩa là \"%s\" (độ tin cậy %.0f%%)", al.text, phrase,
             al.conf * 100);
  else snprintf(cause, sizeof cause, "người dùng ra ký hiệu \"%s\" (độ tin cậy %.0f%%)", al.text, al.conf * 100);
  unsigned long secs = (millis() - al.since) / 1000;

  if (strcmp(kind, "triggered") == 0) {
    snprintf(subject, sizeof subject, "⚠ VSign: BÁO ĐỘNG - %s", al.text);
    snprintf(body, sizeof body,
             "Thiết bị VSign (%s) vừa phát báo động khẩn cấp.\n\n"
             "Nguyên nhân: %s.\n"
             "Thời điểm: %s.\n\n"
             "Hãy liên lạc hoặc đến hỗ trợ ngay. Thiết bị đang kêu chuông và nháy đèn; báo động tắt khi có người "
             "nhấn ngắn nút BOOT trên thiết bị (đừng giữ lâu) hoặc nút Xác nhận trên dashboard.\n\n"
             "-- \nThư tự động từ thiết bị VSign.\n",
             deviceId, cause, when);
  } else if (strcmp(kind, "ack") == 0) {
    snprintf(subject, sizeof subject, "✓ VSign: đã xác nhận - %s", al.text);
    snprintf(body, sizeof body,
             "Báo động lúc %s (%s) đã được xác nhận bởi %s sau %lu giây.\n"
             "Thiết bị đã tắt chuông và trở về bình thường.\n\n-- \nThư tự động từ thiết bị VSign (%s).\n",
             when, cause, strcmp(by, "button") == 0 ? "người bấm nút trên thiết bị" : "dashboard", secs, deviceId);
  } else {
    snprintf(subject, sizeof subject, "⚠ VSign: CHƯA AI PHẢN HỒI - %s", al.text);
    snprintf(body, sizeof body,
             "Báo động lúc %s (%s) đã kêu %lu giây mà chưa ai xác nhận.\n"
             "Chuông đã tắt nhưng đèn vẫn nháy chờ người tới xác nhận. Hãy kiểm tra ngay.\n\n"
             "-- \nThư tự động từ thiết bị VSign (%s).\n",
             when, cause, secs, deviceId);
  }
  mailerQueue(subject, body);
}

void raiseAlarm(const char* label, const char* text, float conf, const char* source) {
  uint32_t now = millis();
  // Bốn trường này luôn thuộc cùng một ký hiệu: ký hiệu mới nhất.
  strlcpy(al.label, label, sizeof al.label);
  strlcpy(al.text, text, sizeof al.text);
  strlcpy(al.source, source, sizeof al.source);
  al.conf = conf;
  if (al.state == Alarm::Idle) {
    al.count = 1;
    al.since = now;
    al.soundSince = now;
    al.state = Alarm::Active;
    noticeUntil = 0;
    al.wallSince = time(nullptr);
    publishAlert("triggered");
    mailAlarm("triggered");      // chỉ gửi một thư mỗi lần báo động; ký hiệu lặp lại không gửi thêm
  } else {                     // đang báo động: ký hiệu lặp lại -> kêu lại từ đầu
    al.count++;
    al.soundSince = now;
    al.state = Alarm::Active;
    publishAlert("repeat");
  }
}

// Giữ nút SOS khi đang báo động: duy trì, kêu lại từ đầu (kể cả khi chuông đã tự tắt). Không gửi thêm mail.
void holdAlarm() {
  al.soundSince = millis();
  al.state = Alarm::Active;
  publishAlert("held", "button");
}

void ackAlarm(const char* by) {
  if (al.state == Alarm::Idle) return;
  al.state = Alarm::Idle;
  publishAlert("ack", by);
  mailAlarm("ack", by);
  char l2[24];
  snprintf(l2, sizeof l2, "bởi %s", strcmp(by, "button") == 0 ? "nút bấm" : by);
  showNotice("Đã xác nhận", l2, 3000);
  beepUntil = millis() + 150;
}

void handleEvent(const Event& ev) {
  switch (ev.type) {
    case EvType::RemoteAck:
      ackAlarm("dashboard");
      break;
    case EvType::NetUp:        // vừa nối (lại) broker: gửi trạng thái hiện tại (retained)
      publishAlert(al.state == Alarm::Idle && al.count == 0 ? "boot" : "sync");
      break;
    case EvType::Prediction:
      Serial.printf("[SIGN] %s (%s) %.0f%%%s -> \"%s\"\n", ev.text, ev.label, ev.conf * 100, ev.sure ? "" : " ?",
                    phraseFor(ev.label) ? phraseFor(ev.label) : ev.text);
      if (isEmergency(ev.label) && ev.sure && ev.conf >= ALERT_MIN_CONF) {
        raiseAlarm(ev.label, ev.text, ev.conf, "sign");
        break;
      }
      strlcpy(last.text, ev.text, sizeof last.text);
      last.phrase = phraseFor(ev.label);
      last.conf = ev.conf;
      last.sure = ev.sure;
      if (al.state == Alarm::Idle) {
        noticeUntil = 0;
        beepUntil = millis() + (ev.sure ? 80 : 30);
        flashUntil = millis() + 150;
      }
      break;
  }
}

// Nút: đọc mỗi 10 ms, chống dội 30 ms.
// Nhấn-thả: xác nhận và tắt báo động (hoặc xem trạng thái mạng khi bình thường).
// Giữ SOS_HOLD_MS: bật SOS, hoặc duy trì báo động đang chạy.
// Báo động bật lên SAU khi đã bắt đầu nhấn (AI nhận ra "Cứu" giữa chừng) thì thả tay không tắt nó: người dùng
// nhấn lúc chưa có báo động nên không phải đang xác nhận. Muốn tắt thì nhấn thêm lần nữa.
void pollButton(uint32_t now) {
  static bool stable = HIGH, lastRaw = HIGH, consumed = false;
  static uint32_t rawAt = 0, pressAt = 0;
  bool raw = digitalRead(PIN_BUTTON);
  if (raw != lastRaw) {
    lastRaw = raw;
    rawAt = now;
  }
  if (now - rawAt > 30 && raw != stable) {
    stable = raw;
    Serial.printf("[BTN] %s\n", stable == LOW ? "nhấn" : "thả");
    if (stable == LOW) {
      pressAt = rawAt;         // lúc chạm nút thật, không phải lúc chống dội xong
      consumed = false;
    } else if (!consumed) {
      if (al.state != Alarm::Idle) {
        // Báo động phải có trước khi nhấn ít nhất 100 ms (nhanh hơn thì chưa ai kịp phản ứng với chuông).
        if (now - al.since >= now - pressAt + 100) ackAlarm("button");
      } else {
        char l2[24];
        snprintf(l2, sizeof l2, "%s", wifiUp ? WiFi.localIP().toString().c_str() : "chưa có WiFi");
        showNotice(deviceId, l2, 3000);
      }
    }
  }
  if (stable == LOW && !consumed && now - pressAt >= SOS_HOLD_MS) {
    consumed = true;
    if (al.state == Alarm::Idle) raiseAlarm("sos", "SOS", 1.0f, "button");
    else holdAlarm();
  }
}

void setBuzzer(bool on, uint16_t freq) {
  static bool curOn = false;
#if BUZZER_PASSIVE
  static uint16_t curFreq = 0;
  if (on == curOn && (!on || freq == curFreq)) return;
  if (on) tone(PIN_BUZZER, freq);
  else noTone(PIN_BUZZER);
  curFreq = freq;
#else
  (void)freq;
  if (on == curOn) return;
#if BUZZER_VOLUME < 100
  uint32_t duty = on ? 255 * BUZZER_VOLUME / 100 : 0;   // kêu nhỏ: xung 25 kHz (tai không nghe được), điện áp trung bình thấp
  ledcWrite(PIN_BUZZER, BUZZER_ON == HIGH ? duty : 255 - duty);
#else
  digitalWrite(PIN_BUZZER, on ? BUZZER_ON : !BUZZER_ON);
#endif
#endif
  curOn = on;
}

void setLed(bool on) {
  digitalWrite(PIN_LED, on);
  digitalWrite(PIN_LED_ONBOARD, on);
}

void driveOutputs(uint32_t now) {
  if (al.state == Alarm::Active && now - al.soundSince >= ALERT_SILENCE_MS) {
    al.state = Alarm::Silenced;
    publishAlert("silenced", "timeout");
    mailAlarm("silenced");
  }
  switch (al.state) {
    case Alarm::Active: {
      uint32_t ph = (now - al.soundSince) % 400;
#if BUZZER_PASSIVE
      setBuzzer(true, ph < 200 ? 2000 : 2700);   // còi hai tông liên tục
#else
      setBuzzer(ph < 250, 0);                    // kêu 250 ms / nghỉ 150 ms
#endif
      setLed((now / 125) % 2);                   // nháy 4 Hz
      break;
    }
    case Alarm::Silenced:
      setBuzzer(false, 0);
      setLed(now % 1000 < 120);                  // chớp ngắn mỗi giây: chờ xác nhận
      break;
    default:
      setBuzzer(now < beepUntil, 2400);
      setLed(now < flashUntil);
  }
}

void drawLines(const char* l1, const char* l2, const char* l3, bool inverted) {
  oled.clearBuffer();
  oled.setFont(u8g2_font_unifont_t_vietnamese1);
  if (inverted) {
    oled.drawBox(0, 0, 128, 64);
    oled.setDrawColor(0);
  } else {
    oled.drawFrame(0, 0, 128, 64);
  }
  oled.drawUTF8(4, 18, l1);
  oled.drawUTF8(4, 38, l2);
  oled.drawUTF8(4, 58, l3);
  oled.setDrawColor(1);
  oled.sendBuffer();
}

// Chia câu thành tối đa maxLines dòng vừa chiều rộng width (ngắt ở dấu cách, đo bằng font hiện tại).
// Còn chữ mà hết dòng thì dòng cuối kết thúc bằng "...". Trả về số dòng.
int wrapText(const char* s, char lines[][64], int maxLines, int width) {
  int n = 0;
  lines[0][0] = 0;
  while (*s && n < maxLines) {
    while (*s == ' ') s++;
    const char* end = strchr(s, ' ');
    size_t wl = end ? (size_t)(end - s) : strlen(s);
    char trial[64];
    snprintf(trial, sizeof trial, "%s%s%.*s", lines[n], *lines[n] ? " " : "", (int)wl, s);
    if (oled.getUTF8Width(trial) <= width || !*lines[n]) {   // vừa dòng (một từ quá dài thì vẫn đặt vào)
      strlcpy(lines[n], trial, 64);
      s += wl;
    } else if (++n < maxLines) {
      lines[n][0] = 0;
    }
  }
  while (*s == ' ') s++;
  if (n >= maxLines) {
    n = maxLines;
    if (*s) strlcat(lines[n - 1], "...", 64);
  } else if (*lines[n]) {
    n++;
  }
  return n;
}

// Màn hình kết quả: câu giao tiếp (tối đa 3 dòng, căn giữa theo chiều dọc) + thanh dưới đảo màu ghi chữ gốc của
// mô hình và độ tin cậy (hoặc "MQTT?" khi mất kết nối broker, vì lúc đó kết quả trên màn hình đã cũ).
void drawResult() {
  oled.clearBuffer();
  oled.setFont(u8g2_font_unifont_t_vietnamese1);
  char lines[3][64];
  int n;
  if (last.sure) {
    n = wrapText(last.phrase ? last.phrase : last.text, lines, 3, 124);
  } else {                     // chưa chắc: không khẳng định thành câu, chỉ hỏi lại
    strlcpy(lines[0], "Có phải là:", 64);
    snprintf(lines[1], 64, "\"%s\"?", last.text);
    strlcpy(lines[2], "Hãy ký chậm lại", 64);
    n = 3;
  }
  int top = (3 - n) * 8;       // ít dòng thì dời xuống cho cân giữa vùng 48 px phía trên
  for (int i = 0; i < n; i++) oled.drawUTF8(2, top + 14 + 16 * i, lines[i]);

  oled.drawBox(0, 48, 128, 16);
  oled.setDrawColor(0);
  char right[16];
  if (!mqttUp) strlcpy(right, "MQTT?", sizeof right);
  else snprintf(right, sizeof right, "%.0f%%", last.conf * 100);
  int rw = oled.getUTF8Width(right);
  oled.drawUTF8(2, 62, last.text);
  oled.drawUTF8(126 - rw, 62, right);
  oled.setDrawColor(1);
  oled.sendBuffer();
}

void drawScreen(uint32_t now) {
  char l2[64], l3[24];
  if (al.state != Alarm::Idle) {
    snprintf(l2, sizeof l2, "%s x%u  %lus", al.text, al.count, (unsigned long)((now - al.since) / 1000));
    bool active = al.state == Alarm::Active;
    drawLines(active ? "! BÁO ĐỘNG !" : "BÁO ĐỘNG", l2, active ? "BOOT: xác nhận" : "Chờ xác nhận",
              active && (now / 400) % 2);
    return;
  }
  if (now < noticeUntil) {
    drawLines(notice1, notice2, "", false);
    return;
  }
  snprintf(l3, sizeof l3, "WiFi:%s MQTT:%s", wifiUp ? "OK" : "--", mqttUp ? "OK" : "--");
  if (*last.text) {
    drawResult();
  } else {
    drawLines("VSign", mqttUp ? "Sẵn sàng" : "Đang kết nối...", l3, false);
  }
}

void uiTask(void*) {
  oled.begin();
  Serial.printf("[UI] OLED đã khởi tạo, nút đang đọc %s\n", digitalRead(PIN_BUTTON) ? "HIGH (thả)" : "LOW (đang nhấn?)");
  uint32_t lastDraw = 0;
  for (;;) {
    Event ev;
    while (xQueueReceive(evQueue, &ev, 0) == pdTRUE) handleEvent(ev);
    // Đọc millis() SAU mỗi bước có thể bật báo động: raiseAlarm() ghi mốc bằng millis(), nếu "now" lấy
    // trước đó thì now - al.soundSince tràn số (uint32) và báo động bị tắt chuông ngay lập tức.
    pollButton(millis());
    uint32_t now = millis();
    driveOutputs(now);
    if (now - lastDraw >= 200) {   // vẽ lại 5 lần/giây (đủ cho nhấp nháy, đồng hồ đếm giây)
      lastDraw = now;
      drawScreen(now);
    }
    vTaskDelay(pdMS_TO_TICKS(10));
  }
}

// ================================================================ luồng mạng

void onMessage(char* topic, byte* payload, unsigned int len) {
  Event ev{};
  if (strcmp(topic, TOPIC_ALERT_ACK) == 0) {
    ev.type = EvType::RemoteAck;
    xQueueSend(evQueue, &ev, 0);
    return;
  }
  JsonDocument doc;
  DeserializationError err = deserializeJson(doc, (const char*)payload, len);   // const: chép chuỗi ra
  if (err) {
    Serial.printf("[MQTT] JSON lỗi (%s), %u byte trên %s\n", err.c_str(), len, topic);
    return;
  }
  ev.type = EvType::Prediction;
  strlcpy(ev.label, doc["label"] | "", sizeof ev.label);
  strlcpy(ev.text, doc["text"] | "?", sizeof ev.text);
  ev.conf = doc["confidence"] | 0.0f;
  ev.sure = doc["sure"] | true;
  if (xQueueSend(evQueue, &ev, 0) != pdTRUE) Serial.println("[MQTT] hàng đợi sự kiện đầy, bỏ bản tin");
}

bool mqttConnect() {
  // Last Will: broker tự đăng "offline" (retained) nếu thiết bị mất kết nối đột ngột.
  if (!mqtt.connect(deviceId, statusTopic, 1, true, "offline")) return false;
  mqtt.publish(statusTopic, "online", true);
  mqtt.subscribe(MQTT_TOPIC, 1);
  mqtt.subscribe(TOPIC_ALERT_ACK, 1);
  return true;
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED, OUTPUT);
  // Dòng ra yếu nhất (~5 mA) để LED cắm thẳng không điện trở không kéo quá dòng chân GPIO.
  gpio_set_drive_capability((gpio_num_t)PIN_LED, GPIO_DRIVE_CAP_0);
  pinMode(PIN_LED_ONBOARD, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_BUZZER, !BUZZER_ON);
#if !BUZZER_PASSIVE && BUZZER_VOLUME < 100
  ledcAttach(PIN_BUZZER, 25000, 8);
  ledcWrite(PIN_BUZZER, BUZZER_ON == HIGH ? 0 : 255);
  Serial.printf("[BUZ] bản test: âm lượng %d%%\n", BUZZER_VOLUME);
#endif
  pinMode(PIN_BUTTON, INPUT_PULLUP);

  uint64_t mac = ESP.getEfuseMac();
  snprintf(deviceId, sizeof deviceId, "vsign-%02x%02x%02x", (uint8_t)(mac >> 24), (uint8_t)(mac >> 32),
           (uint8_t)(mac >> 40));
  snprintf(statusTopic, sizeof statusTopic, "%s%s/status", TOPIC_STATUS_PREFIX, deviceId);
  Serial.printf("\n===== VSign ESP32 %s =====\n", deviceId);

  evQueue = xQueueCreate(8, sizeof(Event));
  outQueue = xQueueCreate(8, sizeof(Outgoing));
  // Ưu tiên cao hơn loop() (1) để màn hình/chuông không bị luồng mạng làm chậm.
  xTaskCreatePinnedToCore(uiTask, "ui", 8192, nullptr, 2, nullptr, 1);
  mailerBegin(deviceId);

  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(MQTT_BUFFER);
  mqtt.setSocketTimeout(3);
  mqtt.setCallback(onMessage);
}

void loop() {
  static uint32_t lastTry = 0, wifiLostAt = 0;
  static bool wasMqtt = false;
  uint32_t now = millis();

  wifiUp = WiFi.status() == WL_CONNECTED;
  if (!wifiUp) {
    mqttUp = false;
    if (!wifiLostAt) wifiLostAt = now;
    if (now - wifiLostAt > 15000) {   // phòng khi tự nối lại không chạy (router khởi động lại lâu)
      Serial.println("[WiFi] chưa kết nối sau 15 s, thử lại");
      WiFi.disconnect();
      WiFi.begin(WIFI_SSID, WIFI_PASS);
      wifiLostAt = now;
    }
    delay(50);
    return;
  }
  wifiLostAt = 0;

  // Giờ thật qua NTP (múi giờ Việt Nam): ghi giờ vào mail và để TLS kiểm tra hạn chứng chỉ.
  // Khởi động SNTP khi đã có WiFi: gọi lúc chưa có mạng thì lần hỏi đầu hỏng và phải chờ ~15 s mới hỏi lại.
  static bool ntpStarted = false, ntpLogged = false;
  if (!ntpStarted) {
    configTzTime("ICT-7", "time.google.com", "pool.ntp.org");   // pool.ntp.org bị chặn ở vài mạng nên để sau
    ntpStarted = true;
  }
  if (!ntpLogged && time(nullptr) > 1700000000) {
    ntpLogged = true;
    char buf[40];
    time_t t = time(nullptr);
    struct tm tm;
    localtime_r(&t, &tm);
    strftime(buf, sizeof buf, "%H:%M:%S %d/%m/%Y", &tm);
    Serial.printf("[NTP] đã đồng bộ giờ: %s (sau %lu ms)\n", buf, millis());
  }

  if (!mqtt.connected()) {
    mqttUp = false;
    if (wasMqtt) {
      Serial.println("[MQTT] mất kết nối, đang nối lại...");
      wasMqtt = false;
    }
    if (now - lastTry > 3000) {
      lastTry = now;
      if (mqttConnect()) {
        Serial.printf("[MQTT] đã nối %s:%d, IP %s\n", MQTT_HOST, MQTT_PORT, WiFi.localIP().toString().c_str());
        wasMqtt = true;
        Event ev{};
        ev.type = EvType::NetUp;
        xQueueSend(evQueue, &ev, 0);
      } else {
        Serial.printf("[MQTT] nối %s:%d lỗi, state=%d\n", MQTT_HOST, MQTT_PORT, mqtt.state());
      }
    }
  } else {
    mqttUp = true;
    mqtt.loop();
    Outgoing o;
    while (xQueueReceive(outQueue, &o, 0) == pdTRUE) mqtt.publish(o.topic, o.payload, o.retain);
  }
  delay(5);
}
