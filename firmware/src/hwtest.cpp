// VSign ESP32 - kiểm tra kết nối phần cứng từng bước.
// Upload:  pio run -e hwtest -t upload && pio device monitor
// Khi khởi động, chạy lần lượt: I2C -> OLED -> LED -> buzzer -> WiFi -> MQTT và in ĐẠT/LỖI.
// Sau đó gõ một ký tự vào serial monitor để chạy lại từng bước (gõ h để xem menu).
#include <Arduino.h>
#include <ArduinoJson.h>
#include <PubSubClient.h>
#include <U8g2lib.h>
#include <WiFi.h>
#include <Wire.h>
#include <driver/gpio.h>

#include "config.h"
#if __has_include("secrets.h")
#include "secrets.h"
#define HAVE_SECRETS 1
#else
#define HAVE_SECRETS 0
#endif

#if OLED_SH1106
U8G2_SH1106_128X64_NONAME_F_HW_I2C oled(U8G2_R0, U8X8_PIN_NONE, PIN_SCL, PIN_SDA);
#else
U8G2_SSD1306_128X64_NONAME_F_HW_I2C oled(U8G2_R0, U8X8_PIN_NONE, PIN_SCL, PIN_SDA);
#endif

WiFiClient net;
PubSubClient mqtt(net);

uint8_t oledAddr = 0;      // 0 = chưa tìm thấy
bool oledReady = false;
uint32_t lastMqttTry = 0;
uint32_t msgCount = 0;

void result(const char* step, bool ok, const char* detail = "") {
  Serial.printf("[%s] %s %s\n", ok ? " ĐẠT" : " LỖI", step, detail);
}

// ---------------------------------------------------------------- OLED
// Vẽ tối đa 3 dòng chữ có dấu trong khung viền (viền giúp thấy ngay hình bị lệch).
void show(const char* l1, const char* l2 = "", const char* l3 = "") {
  if (!oledReady) return;
  oled.clearBuffer();
  oled.drawFrame(0, 0, 128, 64);
  oled.setFont(u8g2_font_unifont_t_vietnamese1);
  oled.drawUTF8(4, 18, l1);
  oled.drawUTF8(4, 38, l2);
  oled.drawUTF8(4, 58, l3);
  oled.sendBuffer();
}

// ---------------------------------------------------------------- bước 2: I2C
bool testI2C() {
  Serial.printf("\n--- Bước 2: quét I2C (SDA=%d, SCL=%d)\n", PIN_SDA, PIN_SCL);
  int found = 0;
  oledAddr = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) {
      Serial.printf("    thiết bị ở 0x%02X\n", a);
      found++;
      if (a == 0x3C || a == 0x3D) oledAddr = a;
    }
  }
  if (found == 0) {
    result("I2C", false, "không thấy thiết bị nào - kiểm tra VCC/GND, SDA/SCL có bị đảo không");
  } else if (!oledAddr) {
    result("I2C", false, "có thiết bị nhưng không phải 0x3C/0x3D");
  } else {
    result("I2C", true, oledAddr == 0x3C ? "OLED ở 0x3C" : "OLED ở 0x3D");
  }
  return oledAddr != 0;
}

// Dò mọi cặp chân để tìm OLED khi bước 2 không thấy gì (màn hình có thể đang cắm chân khác).
void probePins() {
  Serial.println("\n--- Dò OLED trên mọi cặp chân (mất khoảng 20 s)");
  const int pins[] = {5, 13, 14, 16, 17, 18, 19, 21, 22, 23, 26, 27, 32, 33};
  int hits = 0;
  for (int sda : pins) {
    for (int scl : pins) {
      if (sda == scl) continue;
      Wire.end();
      Wire.begin(sda, scl);
      Wire.setTimeOut(20);
      for (uint8_t a : {0x3C, 0x3D}) {
        Wire.beginTransmission(a);
        if (Wire.endTransmission() == 0) {
          Serial.printf("    TÌM THẤY 0x%02X với SDA=GPIO%d, SCL=GPIO%d\n", a, sda, scl);
          hits++;
        }
      }
    }
  }
  Wire.end();
  Wire.begin(PIN_SDA, PIN_SCL);
  if (!hits) Serial.println("    Không thấy ở cặp chân nào - màn hình chưa được cấp nguồn, đứt dây, hoặc hỏng");
}

// ---------------------------------------------------------------- bước 3: OLED
bool testOLED() {
  Serial.println("\n--- Bước 3: OLED");
  if (!oledAddr) {
    result("OLED", false, "bỏ qua vì I2C chưa thấy màn hình");
    return false;
  }
  oled.setI2CAddress(oledAddr << 1);
  oled.begin();
  oledReady = true;
  show("Xin chào", "Cảm ơn", "Tạm biệt");
  result("OLED", true, "đã gửi hình - NHÌN màn hình: khung viền kín 4 cạnh, 3 dòng chữ đủ dấu?");
  Serial.println("    Nếu lệch 2 pixel hoặc nhiễu ở mép: đổi OLED_SH1106 trong include/config.h");
  return true;
}

// ---------------------------------------------------------------- bước 4: LED + buzzer
void testLED() {
  Serial.printf("\n--- Bước 4a: LED (GPIO%d, và LED trên board GPIO%d)\n", PIN_LED, PIN_LED_ONBOARD);
  show("Test LED", "nháy 5 lần");
  for (int i = 0; i < 5; i++) {
    digitalWrite(PIN_LED, HIGH);
    digitalWrite(PIN_LED_ONBOARD, HIGH);
    delay(200);
    digitalWrite(PIN_LED, LOW);
    digitalWrite(PIN_LED_ONBOARD, LOW);
    delay(200);
  }
  result("LED", true, "đã nháy 5 lần - NHÌN: LED ngoài có sáng không? (không sáng: đảo chiều LED)");
}

void beep(int ms) {
  digitalWrite(PIN_BUZZER, BUZZER_ON);
  delay(ms);
  digitalWrite(PIN_BUZZER, !BUZZER_ON);
}

void testBuzzer() {
  Serial.printf("\n--- Bước 4b: buzzer (GPIO%d)\n", PIN_BUZZER);
  show("Test buzzer", "1: mức DC", "2: xung 2kHz");
  Serial.println("    1) mức DC 300 ms  -> buzzer CHỦ ĐỘNG (active) sẽ kêu");
  beep(300);
  delay(700);
  Serial.println("    2) xung 2 kHz 300 ms -> buzzer THỤ ĐỘNG (passive) sẽ kêu rõ");
  tone(PIN_BUZZER, 2000, 300);
  delay(400);
  noTone(PIN_BUZZER);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_BUZZER, !BUZZER_ON);
  result("Buzzer", true, "đã phát 2 kiểu - NGHE: kiểu nào kêu rõ thì đó là loại buzzer của bạn");
}

// ---------------------------------------------------------------- bước 5: WiFi
bool testWiFi() {
  Serial.println("\n--- Bước 5: WiFi");
#if !HAVE_SECRETS
  result("WiFi", false, "chưa có include/secrets.h (chép từ secrets.example.h)");
  return false;
#else
  show("WiFi...", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) {
    delay(300);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() != WL_CONNECTED) {
    result("WiFi", false, "không kết nối được sau 15 s - sai SSID/mật khẩu, hoặc mạng 5 GHz");
    show("WiFi LỖI", WIFI_SSID);
    return false;
  }
  char buf[64];
  snprintf(buf, sizeof buf, "IP %s, RSSI %d dBm", WiFi.localIP().toString().c_str(), WiFi.RSSI());
  result("WiFi", true, buf);
  if (WiFi.RSSI() < -70) Serial.println("    Cảnh báo: sóng yếu (< -70 dBm), dễ rớt kết nối");
  show("WiFi OK", WiFi.localIP().toString().c_str());
  return true;
#endif
}

// ---------------------------------------------------------------- bước 6: MQTT
void onMessage(char* topic, byte* payload, unsigned int len) {
  msgCount++;
  JsonDocument doc;
  DeserializationError err = deserializeJson(doc, payload, len);
  if (err) {
    Serial.printf("    MQTT #%u: JSON lỗi (%s), %u byte\n", msgCount, err.c_str(), len);
    show("JSON lỗi");
    return;
  }
  const char* text = doc["text"] | "?";
  float conf = doc["confidence"] | 0.0f;
  bool sure = doc["sure"] | true;
  Serial.printf("    MQTT #%u: \"%s\" %.0f%%%s (%u byte)\n", msgCount, text, conf * 100,
                sure ? "" : " (không chắc)", len);
  char line2[24];
  snprintf(line2, sizeof line2, "%.0f%%%s", conf * 100, sure ? "" : " ?");
  show(text, line2);
  digitalWrite(PIN_LED, HIGH);
  beep(sure ? 80 : 30);
  delay(150);
  digitalWrite(PIN_LED, LOW);
}

bool mqttConnect() {
#if !HAVE_SECRETS
  return false;
#else
  String id = "vsign-esp32-" + String((uint32_t)ESP.getEfuseMac(), HEX);
  if (!mqtt.connect(id.c_str())) return false;
  mqtt.subscribe(MQTT_TOPIC, 1);
  return true;
#endif
}

bool testMQTT() {
  Serial.println("\n--- Bước 6: MQTT");
#if !HAVE_SECRETS
  result("MQTT", false, "chưa có include/secrets.h");
  return false;
#else
  if (WiFi.status() != WL_CONNECTED) {
    result("MQTT", false, "bỏ qua vì WiFi chưa kết nối");
    return false;
  }
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(MQTT_BUFFER);
  mqtt.setSocketTimeout(3);
  mqtt.setCallback(onMessage);
  Serial.printf("    broker %s:%d, topic %s\n", MQTT_HOST, MQTT_PORT, MQTT_TOPIC);
  if (!mqttConnect()) {
    char buf[96];
    snprintf(buf, sizeof buf, "state=%d - broker chưa chạy, sai IP, chưa mở listener 1883 hoặc bị tường lửa chặn",
             mqtt.state());
    result("MQTT", false, buf);
    show("MQTT LỖI", MQTT_HOST);
    return false;
  }
  result("MQTT", true, "đã subscribe - gửi tin thử từ laptop bằng mosquitto_pub");
  show("MQTT OK", "chờ bản tin...");
  return true;
#endif
}

// ---------------------------------------------------------------- menu
void menu() {
  Serial.println("\nLệnh: i=I2C  p=dò chân OLED  o=OLED  l=LED  b=buzzer  w=WiFi  m=MQTT  a=chạy tất cả  s=trạng thái  h=menu");
}

void status() {
  Serial.printf("\nOLED: %s | WiFi: %s (RSSI %d) | MQTT: %s | bản tin đã nhận: %u | heap: %u\n",
                oledReady ? "sẵn sàng" : "chưa", WiFi.status() == WL_CONNECTED ? "nối" : "mất", WiFi.RSSI(),
                mqtt.connected() ? "nối" : "mất", msgCount, ESP.getFreeHeap());
}

void runAll() {
  testI2C();
  testOLED();
  testLED();
  testBuzzer();
  if (testWiFi()) testMQTT();
  menu();
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED, OUTPUT);
  gpio_set_drive_capability((gpio_num_t)PIN_LED, GPIO_DRIVE_CAP_0);   // LED không điện trở: giới hạn dòng
  pinMode(PIN_LED_ONBOARD, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_BUZZER, !BUZZER_ON);
  Wire.begin(PIN_SDA, PIN_SCL);
  delay(500);
  Serial.println("\n===== VSign ESP32: kiểm tra phần cứng =====");
  runAll();
}

void loop() {
  if (Serial.available()) {
    switch (Serial.read()) {
      case 'i': testI2C(); break;
      case 'p': probePins(); break;
      case 'o': testOLED(); break;
      case 'l': testLED(); break;
      case 'b': testBuzzer(); break;
      case 'w': testWiFi(); break;
      case 'm': testMQTT(); break;
      case 'a': runAll(); break;
      case 's': status(); break;
      case 'h': menu(); break;
    }
  }

  // Tự nối lại broker (thử tắt/bật Mosquitto hoặc router để kiểm tra khả năng phục hồi).
  static bool wasConnected = false;
  if (mqtt.connected()) {
    wasConnected = true;
    mqtt.loop();
  } else if (HAVE_SECRETS && WiFi.status() == WL_CONNECTED && millis() - lastMqttTry > 3000) {
    lastMqttTry = millis();
    if (wasConnected) {
      Serial.println("    MQTT mất kết nối, đang nối lại...");
      show("MQTT mất", "đang nối lại");
      wasConnected = false;
    }
    if (mqttConnect()) {
      Serial.println("    MQTT đã nối lại");
      show("MQTT OK", "chờ bản tin...");
    }
  }
}
