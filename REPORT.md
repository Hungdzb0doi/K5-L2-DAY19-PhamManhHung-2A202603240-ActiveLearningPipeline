# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (cấu hình 50 epoch, `imgsz=640`, `freeze=23`, dùng thống nhất cho tất cả các vòng so sánh).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): `30` ảnh test cố định, tổng `94` box gồm `car`: `76` box, `truck`: `8` box, `pedestrian`: `10` box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `al.py init --seed 42` để chọn ngẫu nhiên có phân tầng 20 ảnh từ nhiều đoạn ghi khác nhau trong pool (các ảnh cùng đoạn cách nhau ít nhất 3 giây), giúp tập huấn luyện khởi đầu có nhiều bối cảnh ánh sáng, góc nhìn và mật độ phương tiện hơn thay vì dồn vào một vài khung hình giống nhau.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ nhất quán [docs/GUIDELINE.md](docs/GUIDELINE.md) cho cả bộ test và 3 vòng train: chỉ gán xe kéo và bỏ phần rơ-moóc đối với xe bán tải kéo rơ-moóc, phân loại pickup thùng thấp chuẩn có khung giá là `car`, van chở hàng thân kín không kính bên là `truck`, và loại bỏ các vật cao dưới 16 px.

## 2. Kết quả từng phase

Bảng tổng hợp từ `results/summary.md` sau khi chạy `python tools/al.py summary`:

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.647 | 0.796 | 0.830 | 0.812 | 0.895 | 0.356 | 0.692 |
| round0 | 20 | 0.717 | 0.827 | 0.862 | 0.844 | 0.928 | 0.583 | 0.639 |
| round1 | 35 | 0.694 | 0.812 | 0.830 | 0.821 | 0.926 | 0.505 | 0.650 |
| round2 | 50 | 0.743 | 0.830 | 0.883 | 0.856 | 0.962 | 0.583 | 0.684 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 53 / 3 / 0 / 6 / 10 | `d19_086.jpg` (độ bất định `0.9071`): ngược sáng hoàng hôn, dãy xe bên trái xếp sát và che khuất một phần (gồm xe tải thùng trắng và xe con), kèm người đi bộ đứng trong bóng râm tối cạnh cột đèn bên phải nên model khó phân biệt ranh giới và lớp. |
| round2 | 15 / 15 | 43 / 0 / 0 / 3 / 2 | `d19_207.jpg` (độ bất định `0.8258`): ánh sáng xiên và bóng cây đổ dài, có xe bị cắt sát mép trái chỉ thấy phần đầu bánh xe và cụm xe đỗ chồng nhau sau cột đèn ở lề phải khiến độ tin cậy dự đoán dao động quanh ngưỡng 0,5. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Sau 50 ảnh huấn luyện ở `round2`, `mAP50` tăng từ `0.647` (baseline) lên `0.743` (`+0.096`), `Precision` tăng từ `0.796` lên `0.830`, `Recall` tăng từ `0.830` lên `0.883` và `F1` tăng từ `0.812` lên `0.856`. Xét theo từng lớp: `car` tăng từ `0.895` lên `0.962`, `truck` tăng từ `0.356` lên `0.583`, riêng `pedestrian` giảm nhẹ so với baseline (`0.692` xuống `0.684`) nhưng vẫn phục hồi dần từ `round0` (`0.639`) → `round1` (`0.650`) → `round2` (`0.684`). Ở `round1`, `mAP50` tạm giảm nhẹ (`0.717` → `0.694`) chủ yếu do AP50 của `truck` giảm (`0.583` → `0.505`) khi thêm các mẫu khó, trước khi tăng rõ rệt ở `round2`.
- **Lớp cải thiện nhiều nhất và lớp kém nhất:**
  - *Cải thiện nhiều nhất:* `truck` (`+0.227` AP50 so với baseline, từ `0.356` lên `0.583`) do bộ trọng số COCO ban đầu định nghĩa `truck` khác với guideline của bài (chẳng hạn van giao hàng thân kín hay pickup); sau khi fine-tune bằng nhãn đúng guideline, model thích nghi rõ rệt. `car` đạt mức cao nhất (`0.962`) vì có nhiều mẫu huấn luyện và đặc trưng rõ ràng.
  - *Kém nhất:* `truck` (`0.583`) vẫn có AP50 thấp nhất trong 3 lớp và `pedestrian` (`0.684`) chưa vượt baseline. Nguyên nhân là số lượng mẫu `truck` và `pedestrian` trong tập train lẫn bộ test đều rất ít (`8` box `truck` và `10` box `pedestrian` trên tập test), trong khi hình dáng van/truck dễ nhầm với `car` và người đi bộ thường nhỏ, đứng trong bóng râm.
- **Lỗi theo ID ảnh (ở `round2`):**
  - *Ví dụ bỏ sót (FN):* Trong `d19_042.jpg`, model bỏ sót người đi bộ (`pedestrian`, kích thước nhỏ khoảng `12×32 px` / `21×21 px`) đứng dưới tán cây rậm tối sát biển STOP bên lề phải và xe tải thùng ở xa (`truck`, khoảng `37×18 px`). Giả thuyết: đối tượng nhỏ sát ngưỡng 16 px và đứng trong vùng bóng râm đậm có độ tương phản rất thấp so với nền tối, trong khi tập train 50 ảnh có ít mẫu người đi bộ ở điều kiện thiếu sáng.
  - *Ví dụ nhận nhầm (FP):* Trong `d19_024.jpg`, model dự đoán nhầm các xe van chở hàng thân kín đậu sát nhau ở bên trái thành `car` (độ tin cậy `0.8054` và `0.7042`) và sinh thêm box `truck` chồng lặp độ tin cậy thấp (`0.3043`). Giả thuyết: các xe van giao hàng màu trắng có kích thước và phần đầu khá giống xe con/minivan nên model vẫn dễ nhầm ranh giới giữa `car` và `truck`, đặc biệt khi nhiều xe xếp sát và che khuất một phần nhau.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** 20 ảnh vòng 0 phân bố đều hơn theo thời gian nên gồm cả nhiều khung hình thoáng, ít xe và dễ nhận diện. Ngược lại, các ảnh model chọn ở `round1` và `round2` tập trung mạnh vào tình huống khó: cảnh đông xe đỗ chồng nhau, bị che khuất bởi cột đèn/cây, ngược sáng có bóng đổ gắt, hoặc có xe van/xe tải dễ gây nhầm lớp. Điều này thể hiện rõ qua số box cần sửa giảm mạnh từ `round1` (`3` chỉnh, `6` thêm, `10` xóa) xuống `round2` (`0` chỉnh, `3` thêm, `2` xóa) khi model ngày càng chắc chắn hơn trên các ca khó.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi:** Số lượng ảnh test nhỏ và chỉ lấy từ 3 đoạn ghi nên độ đa dạng bối cảnh (thời tiết, ban đêm, mật độ người đi bộ) còn hạn chế. Đặc biệt, lớp `truck` chỉ có `8` box và `pedestrian` chỉ có `10` box, nên chỉ cần thêm hoặc bớt 1–2 dự đoán đúng/sai là AP50 đã biến động rất mạnh; do đó biến động nhỏ giữa các vòng (như nhịp giảm nhẹ ở `round1`) có thể chịu nhiễu thống kê chứ chưa hẳn phản ánh xu hướng tổng quát.
- **Vòng dừng và kế hoạch nếu có thêm hai giờ:** Tôi dừng ở `round2` vì đã hoàn thành đủ 2 vòng active learning bắt buộc (50 ảnh train), `mAP50` đạt mức cao nhất (`0.743`) và số chỉnh sửa pre-label đã giảm rõ rệt. Nếu có thêm hai giờ, tôi sẽ: (1) chạy tiếp `round3` và ưu tiên bổ sung thêm ảnh chứa `truck` (nhất là van giao hàng thân kín) và `pedestrian` trong vùng bóng râm/kích thước nhỏ để cân bằng lớp; (2) rà soát lại độ nhất quán nhãn giữa các vòng train đối với các ca ranh giới `car`/`truck`; và (3) mở rộng thêm ảnh đánh giá từ nhiều đoạn đường khác để phép đo ổn định hơn.
