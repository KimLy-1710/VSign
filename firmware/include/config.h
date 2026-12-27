// VSign ESP32 - sơ đồ chân và cấu hình dùng chung.
// Đổi ở đây nếu mạch trên breadboard nối khác.
#pragma once

// OLED 1.3" 128x64 I2C
constexpr int PIN_SDA = 21;
constexpr int PIN_SCL = 22;
// OLED 1.3" thường là SH1106. Nếu hình bị lệch/nhiễu ở mép, đổi thành 0 để dùng SSD1306.
#define OLED_SH1106 1

// LED trạng thái: GPIO -> điện trở 220-330 ohm -> LED -> GND
// Chưa có điện trở: cắm thẳng GPIO4 -> chân dài LED, chân ngắn -> GND. Firmware đặt chân này ở mức
// dòng ra yếu nhất (GPIO_DRIVE_CAP_0) nên LED hơi mờ nhưng đỡ quá dòng. Chỉ nên dùng tạm để demo.
constexpr int PIN_LED = 4;
// LED có sẵn trên board DevKit
constexpr int PIN_LED_ONBOARD = 2;

// Buzzer: GPIO -> buzzer (+), buzzer (-) -> GND
constexpr int PIN_BUZZER = 25;
// Module buzzer kích mức thấp (kêu khi chân I/O = LOW) thì đổi thành LOW.
constexpr int BUZZER_ON = HIGH;
// Buzzer thụ động (chỉ kêu khi được cấp xung, ở hwtest kêu rõ với "xung 2 kHz") thì đổi thành 1
// để báo động phát còi hai tông. Buzzer chủ động (kêu với "mức DC") để 0.
#ifndef BUZZER_PASSIVE
#define BUZZER_PASSIVE 0
#endif
// Âm lượng buzzer chủ động, 1-100 %. 100 = kêu hết cỡ (mặc định). Bản test kêu nhỏ: pio run -e quiet -t upload
#ifndef BUZZER_VOLUME
#define BUZZER_VOLUME 100
#endif

// Nút bấm: mặc định dùng nút BOOT có sẵn trên DevKit (GPIO0, nhấn = LOW), không cần lắp thêm.
// Nút ngoài: nối GPIO -> nút -> GND rồi đổi số chân (chân có pull-up trong, tránh GPIO34-39).
// Lưu ý: giữ nút BOOT lúc cấp điện/reset sẽ vào chế độ nạp firmware.
constexpr int PIN_BUTTON = 0;

// MQTT - khớp với infer_live.py (--topic mặc định)
constexpr char MQTT_TOPIC[] = "sign/prediction";
constexpr int MQTT_BUFFER = 1024;   // bản tin có top3 dài hơn 256 byte mặc định của PubSubClient
// Trạng thái báo động (retained, để dashboard mở sau vẫn thấy báo động đang chạy).
constexpr char TOPIC_ALERT[] = "vsign/alert";
// Xác nhận từ dashboard. KHÔNG gửi retained, nếu không mọi báo động sau sẽ bị xác nhận ngay.
constexpr char TOPIC_ALERT_ACK[] = "vsign/alert/ack";
// vsign/device/<id>/status: "online" / "offline" (Last Will, retained)
constexpr char TOPIC_STATUS_PREFIX[] = "vsign/device/";

// ---------------------------------------------------------------- báo động khẩn cấp
// Ký hiệu (slug trong labels.json) kích hoạt báo động.
constexpr const char* EMERGENCY_LABELS[] = {"cuu", "giup"};
// Chỉ báo động khi mô hình chắc chắn (sure = true) và độ tin cậy top-1 từ mức này trở lên.
constexpr float ALERT_MIN_CONF = 0.6f;
// Chuông kêu và LED nháy nhanh tối đa bao lâu nếu chưa ai xác nhận (5 phút); sau đó tắt chuông, LED chớp chậm chờ
// xác nhận và gửi mail "chưa ai phản hồi". Ký hiệu khẩn cấp lặp lại thì đếm lại từ đầu.
constexpr uint32_t ALERT_SILENCE_MS = 5UL * 60 * 1000;
// Giữ nút lâu chừng này = SOS: bật báo động thủ công, hoặc duy trì báo động đang chạy. Nhấn ngắn hơn = xác nhận, tắt.
constexpr uint32_t SOS_HOLD_MS = 2000;

// ---------------------------------------------------------------- mail báo động
// Tài khoản và người nhận khai báo trong secrets.h (MAIL_FROM, MAIL_APP_PASSWORD, MAIL_TO).
constexpr char MAIL_SMTP_HOST[] = "smtp.gmail.com";
constexpr int MAIL_SMTP_PORT = 465;   // SMTP trên TLS ngay từ đầu
