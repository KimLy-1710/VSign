// Nạp secrets.h (WiFi, broker, mail); chưa có thì dùng giá trị mẫu để vẫn biên dịch được.
#pragma once
#if __has_include("secrets.h")
#include "secrets.h"
#else
#warning "Chưa có include/secrets.h - dùng giá trị mẫu, thiết bị sẽ không vào được WiFi"
#include "secrets.example.h"
#endif

// Gửi mail chỉ bật khi secrets.h khai báo đủ cả ba giá trị.
#if defined(MAIL_FROM) && defined(MAIL_APP_PASSWORD) && defined(MAIL_TO)
#define MAIL_ENABLED 1
#else
#define MAIL_ENABLED 0
#endif
