# Kết quả kiểm tra dữ liệu và training (cập nhật 30/11/2026)

Tài liệu ghi lại: chất lượng dữ liệu tự quay trên Google Drive, kết quả 9 thí nghiệm training, nguyên nhân test thấp hơn val, và các hạn chế.

Tóm tắt:

- Dữ liệu tự quay đạt chất lượng tốt: 298 lượt đã nhập vào `data/`, chỉ 1 lượt bị loại.
- Buổi 2 của trongnhan đã gần đủ: 59/60 lượt (thiếu 1 lượt Chậm lại).
- Mô hình tốt nhất: **Transformer + upper_xy**, đạt **85,7%** trên test buổi 2 (119 mẫu, 2 người). Trung bình 5 seed là 85,5% ± 2,0, tức **vừa chạm mục tiêu ≥ 85%**, chưa vượt chắc chắn.
- Bộ đặc trưng mới `upper_xy` (bỏ z, visibility và hông/chân) tăng test khoảng 9 điểm so với `pose_hands` (76,1% trung bình 5 seed).
- Val cao (97,7%) nhưng test thấp hơn, chủ yếu do ViSL khác dữ liệu tự quay và có quá ít mẫu tự quay trong train. Xem mục 4.

---

## 1. Kiểm tra dữ liệu trên Google Drive

Thư mục Drive `VSign_uploads`, chia theo `<người>/buoi1|buoi2/*.zip` (web app bản 5). Mỗi zip gồm 30 ảnh JPEG, `meta.json` và video gốc `video.webm`.

### 1.1. Số lượt

| Người | Buổi 1 (cần 90) | Buổi 2 (cần 60) |
|---|---|---|
| baotran | 89 đạt (thiếu 1 lượt Đi) | 60 |
| trongnhan | 90 | 60 trên Drive, **59 đạt** |

Lượt duy nhất bị loại là `trongnhan_s2_22_cham_lai_…224608-616`: video kết thúc khi tay chưa về tư thế nghỉ (`sign_cut_end`). Vì vậy ký hiệu 22 Chậm lại của trongnhan buổi 2 chỉ có 1/2 lượt.

### 1.2. Chất lượng

- Toàn bộ zip đều mở được, không file nào hỏng.
- Mỗi lượt có đủ 30 ảnh, `meta.json` và video. Tên file khớp với thư mục người/buổi và với `labels.json`. Không có file trùng.
- Số liệu ghi trong trình duyệt (`meta.json`), đo trên 289 lượt đầu tiên:
  - Tốc độ khung hình 11,7–12 fps.
  - Thấy người trong 100% khung.
  - Thấy tay ≥ 57% khung (ngưỡng tối thiểu 50%).
  - Độ rộng vai 0,23–0,34 cạnh khung (ngưỡng 0,22–0,48).
- Xem ảnh duyệt các lượt bất thường (ký hiệu dài 4–5 s, tỉ lệ thấy tay thấp nhất 0,60): ký hiệu đều trọn vẹn. Các ký hiệu dài là do người quay giữ tư thế lâu.

### 1.3. Điều kiện quay

| Người / buổi | Thời gian quay (giờ VN) | Bối cảnh |
|---|---|---|
| baotran buổi 1 | 25/11 18:09 → 26/11 09:29 | Nền ảo macOS (gradient xanh) |
| baotran buổi 2 | 26/11 10:28–10:44 | Tường trắng, đổi áo, ngồi xa hơn (độ rộng vai trung vị 0,28 so với 0,31) |
| trongnhan buổi 1 | 26/11 22:03–22:14 | Phòng thật, áo cam |
| trongnhan buổi 2 | 26/11 22:41–22:48 | Nền sáng, áo xám |

- Cả hai người đều dùng camera FaceTime HD có sẵn của MacBook, độ phân giải 1280×720. Mã `1C1C:B782` là mã của dòng camera, không phải của một máy cụ thể.
- Các lượt buổi 2 của trongnhan tải lên Drive sau (28–29/11) thực chất đều được quay tối 26/11, không phải quay lại vào ngày khác.

---

## 2. Thiết lập training

- Script: `python train.py --all` (3 mô hình × 3 bộ đặc trưng). Tham số mặc định: 200 epoch, early stopping sau 30 epoch, batch 32, learning rate 1e-3, seed 42, có tăng cường dữ liệu.
- Dữ liệu: 1271 mẫu.
  - ViSL: 973 mẫu.
  - Tự quay buổi 1: 179 mẫu (baotran 89, trongnhan 90).
  - Tự quay buổi 2: 119 mẫu (baotran 60, trongnhan 59).
- Chia tập (`make_splits`):
  - **test** = toàn bộ dữ liệu tự quay buổi 2;
  - **val** = 15% phần còn lại, chia phân tầng theo nhãn: 175 mẫu, gồm 146 ViSL và 29 tự quay buổi 1;
  - **train** = 977 mẫu còn lại, gồm 827 ViSL và 150 tự quay (4–6 mẫu mỗi ký hiệu, so với trung vị 28 mẫu ViSL).
- Đặc trưng (đều chuẩn hóa theo tâm và độ rộng vai):
  - `full`: 1662 giá trị/khung (pose + mặt + 2 tay);
  - `pose_hands`: 258 giá trị/khung (pose + 2 tay);
  - `upper_xy`: 130 giá trị/khung. Chỉ lấy (x, y) của 23 điểm pose thân trên (0–22) và 2 tay. Bỏ z, visibility và 10 điểm hông/chân.

Buổi 2 chỉ dùng để test, nên khi nhập thêm buổi 2 của trongnhan thì tập train/val và các mô hình **không đổi**. Các mô hình `full` và `pose_hands` train ngày 28/11 được giữ nguyên và chỉ test lại trên 119 mẫu.

---

## 3. Kết quả

### 3.1. Bảng tổng hợp (test = buổi 2, 119 mẫu, seed 42)

| Mô hình | Đặc trưng | Tham số | Val | Test | Test F1 | Top-3 | Test baotran (60) | Test trongnhan (59) | TFLite (ms) | TFLite (KB) |
|---|---|---|---|---|---|---|---|---|---|---|
| LSTM | full | 596k | 89,7% | 57,1% | 0,552 | 84,0% | 50,0% | 64,4% | 1,1 | 2576 |
| GRU | full | 450k | 92,6% | 61,3% | 0,583 | 84,0% | 61,7% | 61,0% | 0,8 | 2047 |
| Transformer | full | 482k | 95,4% | 71,4% | 0,686 | 89,9% | 61,7% | 81,4% | 0,1 | 1932 |
| LSTM | pose_hands | 237k | 93,1% | 68,1% | 0,659 | 87,4% | 60,0% | 76,3% | 0,5 | 1173 |
| GRU | pose_hands | 180k | 93,7% | 65,5% | 0,637 | 85,7% | 63,3% | 67,8% | 0,5 | 995 |
| Transformer | pose_hands | 302k | 97,7% | 76,5% | 0,757 | 89,1% | 71,7% | 81,4% | 0,1 | 1230 |
| LSTM | upper_xy | 204k | 90,3% | 73,1% | 0,719 | 89,9% | 66,7% | 79,7% | 0,5 | 1044 |
| GRU | upper_xy | 155k | 94,9% | 71,4% | 0,687 | 88,2% | 65,0% | 78,0% | 0,4 | 898 |
| **Transformer** | **upper_xy** | 286k | **97,7%** | **85,7%** | **0,853** | **94,1%** | **80,0%** | **91,5%** | **0,1** | 1166 |

- Mô hình tốt nhất: `runs/20261129-124732_transformer_upper_xy/`. Thư mục này có `model.tflite`, `config.json`, `confusion_matrix.png` và `classification_report.txt`.
- `runs/results.csv`: các dòng `20261128-19…` là lần chạy với test 60 mẫu (chỉ baotran), các dòng `20261128-21…` là test 108 mẫu, các dòng `20261129-…` là test 119 mẫu. Sáu mô hình `full` và `pose_hands` không được train lại, nên số liệu 119 mẫu của chúng chỉ có trong bảng trên, không có trong `results.csv`.

### 3.2. Transformer trên 5 seed (42, 1, 2, 3, 4)

Mỗi seed đổi cả khởi tạo mô hình lẫn cách chia train/val. Test luôn là 119 mẫu buổi 2.

| | pose_hands | upper_xy |
|---|---|---|
| Test (trung bình ± độ lệch chuẩn) | 76,1% ± 3,2 | **85,5% ± 2,0** |
| Khoảng giữa các seed | 72,3–80,7% | 83,2–88,2% |
| Test F1 | 0,741 | 0,847 |
| Top-3 | 90,1% | 95,1% |
| Test baotran | 71,7% | 79,3% |
| Test trongnhan | 80,7% | 91,9% |

`upper_xy` tốt hơn `pose_hands` ở cả 5 seed. Các mô hình nằm ở `runs/seeds/s<seed>/`.

### 3.3. Val tách theo nguồn (seed 42)

Phần tự quay trong val chỉ có 29 mẫu, nên số liệu cột này còn nhiễu.

| Mô hình | Đặc trưng | ViSL (146) | Tự quay buổi 1 (29) |
|---|---|---|---|
| LSTM | full | 92,5% | 75,9% |
| GRU | full | 94,5% | 82,8% |
| Transformer | full | 96,6% | 89,7% |
| LSTM | pose_hands | 94,5% | 86,2% |
| GRU | pose_hands | 95,2% | 86,2% |
| Transformer | pose_hands | 97,9% | 96,6% |
| LSTM | upper_xy | 93,2% | 75,9% |
| GRU | upper_xy | 95,9% | 89,7% |
| Transformer | upper_xy | 97,3% | 100% |

### 3.4. Ký hiệu hay bị nhầm (thật → đoán)

Với mô hình tốt nhất (Transformer + upper_xy, seed 42):

- **Đồng ý** sai 4/4: nhầm sang Thức dậy ×2 và Họ ×2. Lỗi này lặp lại ở cả 5 seed và ở mọi mô hình khác.
- **Cảm ơn, Đâu, Nói, Nhìn** đúng 2/4: Cảm ơn → Ăn ×2, Đâu → Tôi ×2, Nói → Nghe / Khóc.
- Các lỗi khác mỗi lỗi 1 lần.

So với `pose_hands`, `upper_xy` cải thiện rõ ở Cảm ơn, Đâu, Khóc, Chạy, Xin phép và Nghỉ ngơi. Nhóm còn nhầm là các ký hiệu làm gần mặt hoặc ngực, khác nhau chủ yếu ở hình dạng bàn tay.

Các lỗi lặp lại ở LSTM/GRU: **Nhà → Bệnh viện**, **Trường học → Bệnh viện**, **Mời vào → Chậm lại**, **Giúp → Chiều**, **Xin phép → Tôi / Đâu**.

---

## 4. Vì sao test thấp hơn val

Các thí nghiệm kiểm chứng dưới đây dùng Transformer + pose_hands, cùng siêu tham số, mỗi lần chỉ đổi một yếu tố. Chúng được chạy ngày 28/11 nên test là **108 mẫu**.

| Thí nghiệm | Val ViSL | Test buổi 2 (108) |
|---|---|---|
| Gốc (3 seed) | 97–98% | 74,1 / 75,0 / 75,9% |
| Chỉ train ViSL (2 seed) | 96,6% | 48–49% (trên buổi 1: 55–56%) |
| Chỉ train buổi 1 tự quay (2 seed) | – | 41–53% |
| Thêm một nửa buổi 2 vào train, test nửa còn lại | 96,6% | 84,9% (53 mẫu) |
| Bỏ z + hông/chân + visibility | 96,6% | 82,4% |
| Chọn checkpoint theo val tự quay (29 mẫu) | – | 64,8% |
| Nhân 5 lần mẫu tự quay trong train | 95,2% | 74,1% |

Nguyên nhân, theo mức độ ảnh hưởng:

1. **Lệch miền giữa ViSL và dữ liệu tự quay.** Mô hình chỉ train ViSL đạt 97% trên ViSL nhưng chỉ 48–49% trên buổi 2 và 55–56% trên buổi 1. Buổi 1 cũng thấp như buổi 2, nên vấn đề chính không phải khác buổi quay mà là khác người ký, cách ký và camera so với ViSL.
2. **Quá ít mẫu tự quay.** Train chỉ có 4–6 mẫu tự quay mỗi ký hiệu. Chỉ train buổi 1 thì đạt 41–53%. Thêm 55 mẫu buổi 2 vào train đưa test lên khoảng 85%.
3. **Đặc trưng `pose_hands` bị chi phối bởi phần nhiễu.** Trong 258 giá trị, z của pose chiếm khoảng 51% độ lớn (tổng bình phương) và tọa độ hông/chân chiếm khoảng 27%. Hông/chân nằm ngoài khung hình, MediaPipe chỉ đoán. Tọa độ (x, y) của bàn tay chỉ chiếm khoảng 9%. Bộ `upper_xy` được thêm vào để khắc phục điểm này.
4. **Val không đại diện cho test.** 146/175 mẫu val là ViSL, 29 mẫu còn lại cùng người, cùng buổi với train. Val vì thế đo khả năng khớp ViSL, không báo trước được con số test.
5. **Dự đoán sai vẫn rất tự tin.** Với Transformer + pose_hands, 54% dự đoán sai có độ tin cậy trên 0,9, nên đặt ngưỡng tin cậy không lọc được lỗi.

Các giả thuyết đã kiểm tra và loại:

- **Chọn checkpoint theo val ViSL:** chọn theo 29 mẫu val tự quay còn tệ hơn (64,8%), vì tập này quá nhỏ.
- **Mất cân bằng ViSL / tự quay:** nhân 5 lần mẫu tự quay không cải thiện.
- **Không phát hiện được bàn tay:** baotran buổi 2 chỉ thấy tay phải ở 65% số khung giơ tay, nhưng độ chính xác không giảm theo tỉ lệ này.

## 5. Nhận xét

1. **`upper_xy` tốt hơn `pose_hands`, và `pose_hands` tốt hơn `full`.** Càng bỏ bớt phần không liên quan tới ký hiệu (lưới mặt, z, hông/chân), test càng cao và file mô hình càng nhỏ. Mức tăng của `upper_xy` rõ nhất ở Transformer (hơn 9 điểm), còn LSTM và GRU tăng 5–6 điểm.
2. **Transformer cho kết quả tốt nhất và suy luận nhanh nhất** (khoảng 0,1 ms/mẫu với TFLite) ở cả ba bộ đặc trưng.
3. **trongnhan dễ nhận diện hơn baotran** ở mọi mô hình (91,5% so với 80,0% với mô hình tốt nhất). Có thể vì trongnhan quay buổi 2 chỉ khoảng 30 phút sau buổi 1.
4. **Độ tin cậy của con số test:** test có 119 mẫu của 2 người, mỗi mẫu bằng khoảng 0,8 điểm %. Khoảng tin cậy 95% quanh 85,7% vào khoảng ±6%. Dao động giữa các seed là 83,2–88,2%.
5. **Con số 85,7% có phần lạc quan.** Bộ `upper_xy` được chọn dựa trên chính tập test buổi 2. Muốn có con số khách quan cần một buổi quay mới chưa từng dùng để ra quyết định.

## 6. Hạn chế (cần ghi vào báo cáo)

- Buổi 1 của baotran quay với **nền ảo macOS**. Keypoint vẫn tốt nhưng bối cảnh khác các buổi còn lại.
- **Buổi 2 không quay vào ngày khác** như kế hoạch: baotran quay sau buổi 1 khoảng 1 giờ, trongnhan khoảng 30 phút. Cả hai đều có đổi áo và nền.
- Chỉ có 2 người tự quay, cùng một dòng camera MacBook, và cả hai đều có mặt trong train. Kết quả với người thứ ba chưa từng có trong train chưa được đo, nhiều khả năng thấp hơn.
- Test chỉ có 4 mẫu mỗi ký hiệu (Chậm lại có 3), nên độ chính xác theo từng ký hiệu rất nhiễu.
- **Importer cho kết quả không ổn định:** lượt `trongnhan_s2_01_chao_…224128-844` bị loại (ký hiệu bắt đầu từ 0,00 s) khi chạy chung với 276 lượt khác, nhưng đạt (bắt đầu từ 1,86 s) khi chạy riêng hoặc trong nhóm 49 lượt. Ảnh duyệt cho thấy ký hiệu trọn vẹn, nên lượt này được giữ lại. Lượt `baotran_s2_28_chieu_…104329-318` cũng bị loại lúc kiểm tra nhưng đạt khi nhập. Nghi ngờ trạng thái theo dõi của MediaPipe bị mang sang giữa các video. Cần kiểm tra xem có lượt tốt nào khác cũng bị loại oan không.

## 7. Hướng cải thiện

- Quay thêm dữ liệu tự quay, ưu tiên thêm người và thêm buổi. Đây là yếu tố kéo test lên nhiều nhất.
- Dành một buổi quay hoặc một người riêng làm val, để chọn mô hình mà không dùng tới tập test.
- Thử biểu diễn bàn tay theo cổ tay (tọa độ ngón tay trừ tọa độ cổ tay) để hình dạng tay rõ hơn, nhắm vào nhóm Đồng ý / Cảm ơn / Đâu / Nói.

---

## 8. Cách tái tạo kết quả

```bash
python import_web_takes.py --src "<thư mục zip đã tải từ Drive>"   # nhập lượt quay → data/raw, data/manifest.csv
python train.py --all                                              # 9 thí nghiệm → runs/, runs/results.csv
python train.py --model transformer --features upper_xy --seed 1 --runs-dir runs/seeds/s1   # một seed khác
python analyze_runs.py 9                                           # val tách theo nguồn, test theo từng người, ký hiệu hay nhầm
```

Thư mục `data/` và `runs/` không đưa vào git, nên muốn tái tạo cần có dữ liệu ViSL đã xử lý và các zip trên Drive.
