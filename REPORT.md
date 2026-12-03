# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (cấu hình train: `epochs=50`, `imgsz=640`, `freeze=23`, `batch=8`, `optimizer=AdamW`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test; tổng 87 box gồm 78 `car`, 9 `truck`, 0 `pedestrian`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `python3 tools/al.py init --seed 42` để lấy ngẫu nhiên có kiểm soát 20 ảnh trải đều các đoạn ghi trong `data/pool/images/`, đảm bảo hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây để tránh trùng lặp khung hình liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Áp dụng đúng `docs/GUIDELINE.md` (ngưỡng chiều cao ≥ 16 px, không gán rơ-moóc/xe buýt/phản chiếu; pickup thùng thấp chuẩn gán `car`, pickup thùng cao chuyên dụng gán `truck`); không phát sinh quy ước ngoại lệ.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.561 | 0.694 | 0.782 | 0.735 | 0.843 | 0.278 | – |
| round0 | 20 | 0.720 | 0.796 | 0.851 | 0.822 | 0.892 | 0.548 | – |
| round1 | 35 | 0.626 | 0.753 | 0.839 | 0.793 | 0.889 | 0.362 | – |
| round2 | 50 | 0.620 | 0.714 | 0.862 | 0.781 | 0.881 | 0.358 | – |
| round3 | 65 | 0.609 | 0.679 | 0.828 | 0.746 | 0.877 | 0.342 | – |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 63 / 4 / 1 / 4 / 2 | `d19_097.jpg` (uncertainty `0.9482`, 7 box): nhiều xe ở xa/chồng nhau nên độ tin cậy quanh 0,5. |
| round2 | 15 / 15 | 34 / 1 / 1 / 9 / 4 | `d19_012.jpg` (uncertainty `0.7973`, 7 box): có vật thể nhỏ/bị che khuất một phần và khó phân biệt `car`/`truck`. |
| round3 | 15 / 15 | 25 / 0 / 1 / 1 / 2 | `d19_015.jpg` (uncertainty `0.5614`, 4 box); `d19_061.jpg`, `d19_110.jpg` (`0.5000`, 0 box): model không chắc chắn ở ảnh thưa hoặc có xe xa. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Sau train, `round0` tăng mạnh so với `baseline` (`mAP50` 0.720 vs 0.561; `AP50 car` 0.892 vs 0.843; `AP50 truck` 0.548 vs 0.278). Từ `round1` đến `round3`, `AP50 car` giữ ổn định (0.889 → 0.881 → 0.877) và vẫn cao hơn baseline, nhưng `AP50 truck` giảm (0.362 → 0.358 → 0.342) làm `mAP50` giảm còn 0.609 ở `round3` (vẫn cao hơn baseline 0.561).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Ở `round0`, `truck` cải thiện nhiều nhất (+0.270 AP50 so với baseline) nhưng cũng là lớp kém nhất và biến động mạnh nhất ở các vòng sau (0.548 → 0.342), do số mẫu `truck` trong bộ test rất ít (9 box) và dễ nhầm với `car` (SUV/pickup/van) hoặc bị phạt FP khi model dự đoán thêm `truck`. `pedestrian` không có nhãn trong test (0 box) nên AP50 là `–` (model có 6 FP ở `round3`).
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - **Bỏ sót (FN):** `d19_042.jpg` — box `car` `[188, 150, 225, 166]` (cao ~16 px, ngay sát ngưỡng kích thước và ở vùng xa) không có dự đoán nào ở ngưỡng `conf >= 0.25`.
  - **Nhận nhầm (FP):** `d19_037.jpg` — xe `[157, 124, 398, 211]` trong GT là `car` nhưng `round3` dự đoán thành `truck` (`[160.3, 128.6, 401.6, 212.7]`, `conf=0.8937`), gây ra đồng thời FP cho `truck` và FN cho `car`, giả thuyết do kích thước/dáng xe lớn hoặc góc nhìn dễ nhầm giữa `car` và `truck`.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 lấy ngẫu nhiên phân tầng theo đoạn ghi nên đa số là ảnh rõ, dễ gán. Các vòng 1–3 model chủ động chọn ảnh có độ bất định cao (xe xa, chồng lấn, thiếu sáng hoặc 0 box), tập trung vào các ca ranh giới mà model hay phân vân.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ có 30 ảnh từ 3 đoạn ghi nên không đại diện cho mọi điều kiện giao thông; đặc biệt lớp `truck` chỉ có 9 box và `pedestrian` có 0 box nên `AP50 truck` nhạy với 1–2 ca nhầm lớp (`car`/`truck`), còn `AP50 pedestrian` không đo được. Do chỉ đóng băng backbone (`freeze=23`) và train đầu phát hiện 50 epoch, việc tăng thêm ảnh khó ở `round1`–`round3` cũng có thể làm `precision` giảm nhẹ trên bộ test nhỏ này.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Đã chạy hết vòng 3 (tổng 65 ảnh train) và dừng tại đây. Nếu có thêm hai giờ, sẽ kiểm tra lại các ca `car`/`truck` dễ nhầm (như `d19_037.jpg`, `d19_042.jpg`) và rà soát tính nhất quán nhãn giữa các vòng train để giảm FP cho `truck`.
