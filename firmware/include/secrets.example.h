// Chép file này thành secrets.h (đã nằm trong .gitignore) rồi điền thông tin thật.
// ESP32 chỉ bắt được WiFi 2.4 GHz.
#pragma once

#define WIFI_SSID "ten-wifi"
#define WIFI_PASS "mat-khau-wifi"

// IP LAN của laptop chạy Mosquitto (không phải localhost). Xem bằng: ipconfig getifaddr en0
#define MQTT_HOST "192.168.1.10"
#define MQTT_PORT 1883

// Gửi mail báo động tới người thân (tuỳ chọn). Bỏ dấu // ở 3 dòng #define dưới đây để bật.
// MAIL_FROM: Gmail RIÊNG cho thiết bị (đừng dùng Gmail cá nhân, vì mật khẩu nằm trong ESP32).
// MAIL_APP_PASSWORD: "Mật khẩu ứng dụng" 16 ký tự, tạo ở https://myaccount.google.com/apppasswords
//   (phải bật Xác minh 2 bước trước). Không phải mật khẩu đăng nhập Gmail.
// MAIL_TO: một hoặc nhiều địa chỉ nhận, cách nhau bằng dấu phẩy.
// #define MAIL_FROM "vsign.thietbi@gmail.com"
// #define MAIL_APP_PASSWORD "abcd efgh ijkl mnop"
// #define MAIL_TO "nguoithan1@gmail.com,nguoithan2@gmail.com"
