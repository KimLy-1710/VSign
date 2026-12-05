// Gửi mail qua SMTP trên TLS (RFC 5321 + RFC 8314: TLS ngay từ đầu ở cổng 465), tự viết, không dùng thư viện mail.
// Hội thoại với máy chủ:
//   <- 220            (chào)
//   -> EHLO <tên>     <- 250
//   -> AUTH LOGIN     <- 334, gửi email (base64) <- 334, gửi mật khẩu ứng dụng (base64) <- 235
//   -> MAIL FROM:<>   <- 250 ;  -> RCPT TO:<> (mỗi người nhận) <- 250
//   -> DATA           <- 354 ;  tiêu đề + nội dung (base64, UTF-8) + "." <- 250 ;  -> QUIT
#include "mailer.h"

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <mbedtls/base64.h>
#include <time.h>

#include "app_secrets.h"
#include "config.h"
#include "mail_ca.h"

#if MAIL_ENABLED

namespace {

QueueHandle_t mailQueue;
char ehloName[32];

// ---------------------------------------------------------------- base64

String b64(const uint8_t* data, size_t len) {
  size_t outLen = 0;
  String out;
  out.reserve(4 * ((len + 2) / 3) + 1);
  char buf[4 * ((57 + 2) / 3) + 1];
  for (size_t i = 0; i < len; i += 57) {             // 57 byte -> đúng 76 ký tự base64
    size_t n = min((size_t)57, len - i);
    mbedtls_base64_encode((unsigned char*)buf, sizeof buf, &outLen, data + i, n);
    buf[outLen] = 0;
    out += buf;
  }
  return out;
}

String b64(const char* s) { return b64((const uint8_t*)s, strlen(s)); }

// Tiêu đề có dấu: chia thành các "encoded word" =?UTF-8?B?...?= (RFC 2047), mỗi đoạn tối đa 45 byte
// và không cắt giữa một ký tự UTF-8 nhiều byte.
String encodeSubject(const char* s) {
  String out;
  size_t len = strlen(s), i = 0;
  while (i < len) {
    size_t n = min((size_t)45, len - i);
    while (i + n < len && n > 0 && ((uint8_t)s[i + n] & 0xC0) == 0x80) n--;
    if (out.length()) out += "\r\n ";                  // gấp dòng tiêu đề
    out += "=?UTF-8?B?" + b64((const uint8_t*)s + i, n) + "?=";
    i += n;
  }
  return out;
}

// ---------------------------------------------------------------- SMTP

bool readLine(WiFiClientSecure& c, char* buf, size_t len, uint32_t deadline) {
  size_t n = 0;
  while ((int32_t)(deadline - millis()) > 0) {
    int ch = c.read();
    if (ch < 0) {
      if (!c.connected()) return false;
      delay(5);
      continue;
    }
    if (ch == '\n') {
      if (n && buf[n - 1] == '\r') n--;
      buf[n] = 0;
      return true;
    }
    if (n < len - 1) buf[n++] = (char)ch;
  }
  return false;
}

// Đọc một phản hồi (có thể nhiều dòng "250-...") và trả về mã 3 chữ số, -1 nếu hết giờ / mất kết nối.
int reply(WiFiClientSecure& c, char* buf, size_t len) {
  uint32_t deadline = millis() + 15000;
  while (readLine(c, buf, len, deadline)) {
    if (strlen(buf) >= 3 && (buf[3] == ' ' || buf[3] == 0)) return atoi(buf);
  }
  buf[0] = 0;
  return -1;
}

// Gửi một lệnh, kiểm tra mã trả về. shown: chữ in ra serial thay cho lệnh (che email/mật khẩu).
bool command(WiFiClientSecure& c, const String& line, int expect, const char* shown = nullptr) {
  char buf[160];
  c.print(line);
  c.print("\r\n");
  int code = reply(c, buf, sizeof buf);
  bool ok = code == expect || (expect == 250 && code == 251);
  if (!ok) Serial.printf("[MAIL] %s -> lỗi: %s\n", shown ? shown : line.c_str(), code < 0 ? "hết giờ chờ" : buf);
  return ok;
}

String dateHeader() {
  time_t now = time(nullptr);
  struct tm t;
  localtime_r(&now, &t);
  char buf[48];
  strftime(buf, sizeof buf, "%a, %d %b %Y %H:%M:%S %z", &t);
  return buf;
}

bool sendMail(const MailJob& j) {
  WiFiClientSecure c;
  c.setCACert(MAIL_ROOT_CA);
  uint32_t t0 = millis();
  if (!c.connect(MAIL_SMTP_HOST, MAIL_SMTP_PORT)) {
    char err[96] = "";
    c.lastError(err, sizeof err);
    Serial.printf("[MAIL] không mở được TLS tới %s:%d (%s)\n", MAIL_SMTP_HOST, MAIL_SMTP_PORT, err);
    return false;
  }
  char buf[160];
  if (reply(c, buf, sizeof buf) != 220) {
    Serial.printf("[MAIL] máy chủ không chào: %s\n", buf);
    return false;
  }

  String pass = MAIL_APP_PASSWORD;
  pass.replace(" ", "");                               // Google hiển thị mật khẩu ứng dụng có dấu cách
  if (!command(c, String("EHLO ") + ehloName, 250) ||
      !command(c, "AUTH LOGIN", 334) ||
      !command(c, b64(MAIL_FROM), 334, "<email gửi>") ||
      !command(c, b64(pass.c_str()), 235, "<mật khẩu ứng dụng> (sai mật khẩu hoặc chưa bật xác minh 2 bước?)") ||
      !command(c, String("MAIL FROM:<") + MAIL_FROM + ">", 250)) {
    return false;
  }

  String to = MAIL_TO, toHeader;
  int start = 0;
  while (start < (int)to.length()) {                   // MAIL_TO: "a@x.com,b@y.com"
    int comma = to.indexOf(',', start);
    if (comma < 0) comma = to.length();
    String addr = to.substring(start, comma);
    addr.trim();
    start = comma + 1;
    if (!addr.length()) continue;
    if (!command(c, "RCPT TO:<" + addr + ">", 250)) return false;
    if (toHeader.length()) toHeader += ", ";
    toHeader += addr;
  }

  if (!command(c, "DATA", 354)) return false;
  String msg;
  msg.reserve(1600);
  msg += String("From: VSign <") + MAIL_FROM + ">\r\n";
  msg += "To: " + toHeader + "\r\n";
  msg += "Subject: " + encodeSubject(j.subject) + "\r\n";
  if (time(nullptr) > 1700000000) msg += "Date: " + dateHeader() + "\r\n";
  msg += "MIME-Version: 1.0\r\n";
  msg += "Content-Type: text/plain; charset=UTF-8\r\n";
  msg += "Content-Transfer-Encoding: base64\r\n\r\n";
  String body = b64(j.body);
  for (size_t i = 0; i < body.length(); i += 76) msg += body.substring(i, i + 76) + "\r\n";
  c.print(msg);
  if (!command(c, ".", 250, "<nội dung thư>")) return false;
  command(c, "QUIT", 221);
  Serial.printf("[MAIL] đã gửi \"%s\" tới %s (%lu ms)\n", j.subject, toHeader.c_str(), millis() - t0);
  return true;
}

void mailTask(void*) {
  MailJob j;
  for (;;) {
    xQueueReceive(mailQueue, &j, portMAX_DELAY);
    for (int attempt = 1;; attempt++) {
      // Cần WiFi, và giờ NTP để kiểm tra hạn chứng chỉ TLS (chờ giờ tối đa 30 s rồi vẫn thử).
      uint32_t waitFrom = millis();
      while (WiFi.status() != WL_CONNECTED || (time(nullptr) < 1700000000 && millis() - waitFrom < 30000))
        vTaskDelay(pdMS_TO_TICKS(500));
      Serial.printf("[MAIL] đang gửi \"%s\" (lần %d)\n", j.subject, attempt);
      if (sendMail(j)) break;
      if (attempt >= 4) {
        Serial.println("[MAIL] bỏ thư sau 4 lần thử");
        break;
      }
      vTaskDelay(pdMS_TO_TICKS(10000 * attempt));       // 10 s, 20 s, 30 s
    }
  }
}

}  // namespace

void mailerBegin(const char* deviceId) {
  strlcpy(ehloName, deviceId, sizeof ehloName);
  mailQueue = xQueueCreate(4, sizeof(MailJob));
  // TLS cần ngăn xếp lớn; chạy trên lõi 0 để không tranh lõi với task giao diện.
  xTaskCreatePinnedToCore(mailTask, "mail", 12288, nullptr, 1, nullptr, 0);
  Serial.printf("[MAIL] bật: %s -> %s\n", MAIL_FROM, MAIL_TO);
}

bool mailerQueue(const char* subject, const char* body) {
  MailJob j{};
  strlcpy(j.subject, subject, sizeof j.subject);
  strlcpy(j.body, body, sizeof j.body);
  if (xQueueSend(mailQueue, &j, 0) != pdTRUE) {
    Serial.println("[MAIL] hàng đợi thư đầy, bỏ thư");
    return false;
  }
  return true;
}

bool mailerEnabled() { return true; }

#else  // chưa cấu hình mail trong secrets.h

void mailerBegin(const char*) { Serial.println("[MAIL] tắt (chưa khai báo MAIL_FROM / MAIL_APP_PASSWORD / MAIL_TO)"); }
bool mailerQueue(const char*, const char*) { return false; }
bool mailerEnabled() { return false; }

#endif
