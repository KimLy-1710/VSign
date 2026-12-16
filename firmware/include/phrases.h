// Mẫu câu giao tiếp hiển thị trên OLED cho từng ký hiệu (slug trong labels.json).
// Mô hình chỉ nhận ra từng từ đơn ("Cảm ơn", "Bệnh viện"); ESP32 đổi sang câu đầy đủ, lịch sự để người nghe
// hiểu ngay ý người ký. Sửa câu tuỳ ý ở đây rồi nạp lại firmware.
//
// Màn hình 128×64 với font unifont tiếng Việt: mỗi dòng khoảng 15 ký tự, câu được chia tối đa 3 dòng
// (ngắt theo từ). Câu dài hơn ~45 ký tự sẽ bị cắt ở cuối dòng 3, nên giữ câu ngắn gọn.
// Ký hiệu không có trong bảng thì hiện nguyên chữ mô hình gửi ("text" trong bản tin MQTT).
#pragma once
#include <string.h>

struct Phrase {
  const char* label;
  const char* text;
};

static const Phrase PHRASES[] = {
    {"chao", "Xin chào, rất vui được gặp bạn!"},
    {"cam_on", "Xin cảm ơn bạn rất nhiều!"},
    {"dong_y", "Vâng, tôi đồng ý với bạn."},
    {"moi_vao", "Xin mời bạn vào trong nhà."},
    {"giup", "Làm ơn giúp tôi với!"},
    {"xin_phep", "Cho tôi xin phép một chút nhé."},
    {"toi", "Tôi muốn nói điều này."},
    {"ho", "Họ là những người đó."},
    {"dau", "Xin hỏi, ở đâu vậy ạ?"},
    {"an", "Tôi muốn ăn một chút."},
    {"uong", "Cho tôi xin một cốc nước."},
    {"di", "Chúng ta cùng đi nhé."},
    {"chay", "Chạy đi, nhanh lên!"},
    {"nghe", "Tôi đang lắng nghe bạn."},
    {"nhin", "Bạn hãy nhìn đây giúp tôi."},
    {"noi", "Bạn nói lại giúp tôi nhé."},
    {"biet", "Tôi biết rồi, cảm ơn bạn."},
    {"nho", "Tôi nhớ rồi ạ."},
    {"mua", "Tôi muốn mua cái này."},
    {"nghi_ngoi", "Tôi muốn nghỉ ngơi một chút."},
    {"thuc_day", "Tôi đã thức dậy rồi."},
    {"cham_lai", "Bạn nói chậm lại giúp tôi."},
    {"nha", "Tôi muốn về nhà."},
    {"truong_hoc", "Tôi muốn đến trường học."},
    {"benh_vien", "Giúp tôi đến bệnh viện."},
    {"hom_nay", "Hôm nay bạn khỏe không?"},
    {"trua", "Chúc bạn buổi trưa vui vẻ."},
    {"chieu", "Chúc bạn buổi chiều vui vẻ."},
    {"cuu", "Cứu tôi với!"},
    {"khoc", "Tôi đang rất buồn."},
};

// Câu cho một nhãn; nullptr nếu không có trong bảng.
inline const char* phraseFor(const char* label) {
  for (const Phrase& p : PHRASES)
    if (strcmp(p.label, label) == 0) return p.text;
  return nullptr;
}
