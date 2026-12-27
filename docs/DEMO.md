# Trình diễn NeuroScope trong 7 phút 30 giây

Trước buổi bảo vệ, chạy từ gốc theo [hướng dẫn NeuroScope](NEUROSCOPE.md), mở localhost:8501 ở mức zoom 100%, đi qua ba trang đầu để nạp thư viện. Chuẩn bị máy chiếu 1366 × 768 trở lên. Nếu cần thêm không gian, thu sidebar bằng mũi tên góc trái. Ảnh trong evidence chỉ để kiểm tra lại.

## Trình diễn bằng dữ liệu của nhóm

1. Tại Tổng quan, bấm **Mở EEG thật · sub-010 · Derivatives**. Nếu vừa clone repo, xem [hướng dẫn lấy riêng mẫu](NEUROSCOPE.md). Muốn thử Raw, chọn Dataset → Raw → Nạp EEG rồi vào Xử lý DSP → DSP nhóm. FastICA là tùy chọn.
2. Với Derivatives, chọn **Xử lý DSP → DSP nhóm → Dùng cấu hình AI**. Kiểm tra 639 khung, giữ 638. Mở Phổ & Topomap để xem tín hiệu sau lấy mẫu lại.
3. Tắt AI Preview, vào **Phân loại AI → AD / FTD / CN → Chạy phân loại**. Xem kết quả bốn mô hình. Chọn LR để xem timeline 4 giây, bước 2 giây. HyperBrainNet chỉ cho điểm cấp người. Bài toán AD/CN có checkpoint và fold riêng.
4. Nhấn **Xem kết quả đã tính trước** để so với dữ liệu đã xuất của nhóm. Với sub-010, HyperBrainNet dự đoán CN ở cả hai cách. Mở **Điểm từng nhánh HyperBrainNet** ngay sau khi chạy trực tiếp để xem đóng góp của hai nhánh. Nhãn tham chiếu AD. Đây là ví dụ dự đoán sai. Không suy diễn hiệu năng từ một người.
5. Mở **Đánh giá** với Preview tắt để xem 88 người, 5 fold, ma trận nhầm lẫn, ROC và bảng so sánh. Chọn **Thí nghiệm DSP** để so Raw đã lọc với Derivatives. Trong **5×5 CV và LOSO**, chỉ ra 67,05% của HyperBrainNet so với 75% của riêng nhánh II trên LOSO. **Nhị phân** có bảng riêng cho AD/CN và AD + FTD/CN. Blind Demo ẩn ID, nhãn và MMSE trước dự đoán. Khi máy chỉ có một người, không có sự đa dạng khi chọn ngẫu nhiên.

## Phương án dự phòng

Kịch bản này dùng EEG mô phỏng và giao diện AI Preview. Nói rõ đây là thí nghiệm thuật toán trên tín hiệu tổng hợp. Không có kết quả phân loại bệnh cho tín hiệu này.

| Thời gian | Thao tác và ý cần trình bày |
|---|---|
| 0:00–0:45 | Tổng quan → Chọn bản ghi → Mô phỏng → seed 42 → Tạo tín hiệu. Xem 19 kênh, 500 Hz, 60 s, mở Chất lượng bản ghi. Chọn vùng trán rồi phóng to sóng. |
| 0:45–2:30 | Xử lý DSP → Bộ lọc & nhiễu → 50 Hz, 30 µV. Giữ Notch 50 Hz Q 30 và các khối mặc định. Bấm Áp dụng, đóng bảng bằng Escape. So sánh ba sóng Fp1 trong 0–5 s, xem đỉnh 50 Hz trên Welch PSD và công suất 49–51 Hz. Chỉ số này phản ánh cả chuỗi xử lý. Muốn cô lập Notch hãy tắt các khối còn lại. |
| 2:30–3:30 | Xóa nhiễu rồi Đặt lại. Đối chiếu RMS, đỉnh–đỉnh và các epoch. Chỉ ra đáp ứng một lượt và hai chiều. Giải thích CAR trừ trung bình điện cực và resampling có chống alias. |
| 3:30–4:30 | Phổ & Topomap → Phát, Tạm dừng, +2 s, Tua tới 30 s. Quan sát dải đánh dấu trên STFT, vị trí đỉnh Welch và sáu bản đồ của cùng khung. Đổi chồng lấp và tốc độ. Đổi bước từ 2 sang 4 giây. Bản đồ biểu diễn công suất da đầu. |
| 4:30–5:45 | Xem bảng băng tần, so Theta/Alpha theo kênh và theo phổ trung bình. Ở Phân loại AI, giải thích vì sao không có suy luận cho mẫu này. Bật AI Preview. Nêu rõ các điểm được tạo riêng để minh họa. Đổi EEGNet sang SVM, kéo tới 16 s để chỉ ra epoch bị loại rồi về khung có điểm. Đối chiếu ba thanh điểm mức người và từng epoch. |
| 5:45–6:45 | So sánh seed 42 và 73, chọn cùng kênh, đổi mốc bắt đầu. Đọc Alpha, Theta, tỷ số, hai STFT và cặp bản đồ có chung thang màu. Đây là hai mẫu tổng hợp. |
| 6:45–7:30 | Đánh giá → bật AI Preview nếu chưa bật. Chỉ hướng đọc hàng nhãn thật, cột dự đoán, ROC và bảng model. Đây là bộ ví dụ độc lập gồm 36 hồ sơ, không phải tỷ lệ nghiên cứu. Tắt Preview để giải thích đối chứng đã lưu của Raw DSP và Derivatives. Trở về Tổng quan, nêu giới hạn và nguồn cần bổ sung. |

## Khi đã có tài nguyên được xác minh

- Thay bước đầu bằng Blind Demo. Nếu không có người đủ điều kiện, dùng bản ghi thật dự phòng đã kiểm tra ở Dataset và không gọi đó là demo ẩn nhãn.
- Ở phút 4:30, dùng cấu hình AI đã xác minh, chạy từng model hoặc tất cả. Đối chiếu fold, epoch hợp lệ và thời gian. Chọn dòng timeline, xem sóng và bản đồ, quay lại mở nhãn. Không cam kết mô hình đoán đúng. Với OOF lưu sẵn, chọn Xem kết quả đã tính trước và nói rõ nguồn.
- Thoát Blind Demo trước khi chọn A/B thật hoặc mở đánh giá. Thao tác thoát xóa phiên ẩn và quay về mô phỏng, cần chọn lại nguồn. Ở phút 6:45 xem Macro-F1, Balanced Accuracy, ma trận, trường hợp sai, kiểm tra điều kiện ghép fold trước khi so sánh DSP.
- Thiếu .fdt thì nạp lại cùng .set đúng tên. Nếu dữ liệu hoặc trọng số thiếu hãy quay về kịch bản seed 42. Bản ghi mẫu cục bộ được đặt trong Data/ và không được đưa lên Git.
