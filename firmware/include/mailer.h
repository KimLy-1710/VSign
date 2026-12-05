// Gửi mail báo động trực tiếp từ ESP32 qua SMTP + TLS (Gmail, cổng 465).
// Chạy trong task FreeRTOS riêng: mailerQueue() trả về ngay, việc bắt tay TLS (vài giây) không làm
// chậm chuông báo động hay MQTT. Gửi lỗi thì thử lại tối đa 4 lần, chờ có WiFi và giờ NTP.
#pragma once
#include <Arduino.h>

struct MailJob {
  char subject[96];
  char body[768];
};

// Tạo hàng đợi và task gửi mail. Không làm gì nếu secrets.h chưa khai báo mail.
void mailerBegin(const char* deviceId);
// Xếp một thư vào hàng đợi (không chặn). Trả về false nếu mail tắt hoặc hàng đợi đầy.
bool mailerQueue(const char* subject, const char* body);
bool mailerEnabled();
