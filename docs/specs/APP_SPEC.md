# NeuroScope | Đặc tả phần 5

## Mục tiêu và phạm vi

Ứng dụng phục vụ bảo vệ đồ án Xử lý tín hiệu số. Người xem có thể theo dõi một bản ghi từ dạng sóng thô, quan sát tác dụng của bộ lọc, phân tích phổ và phân bố trên da đầu, sau đó xem cách mô hình phân loại từng đoạn và cả người. Kết quả chỉ phục vụ nghiên cứu, không dùng để chẩn đoán y khoa.

Dữ liệu đích là OpenNeuro ds004504, EEG nghỉ nhắm mắt, 88 người (36 AD, 23 FTD, 29 CN), 19 kênh EEG, tần số gốc dự kiến 500 Hz. Đọc thông số thực tế từ file. Không giả định mọi file upload đều giống dataset.

Dùng Python, Streamlit, MNE, SciPy, NumPy, Plotly và Matplotlib. Nạp PyTorch và scikit-learn khi cần. Ưu tiên môi trường sẵn có. Chạy bằng một lệnh được ghi trong README, mặc định python -m streamlit run scripts/app.py. Không cần máy chủ riêng, tài khoản, cơ sở dữ liệu hay Internet khi demo.

## Giao diện dùng chung

- UI tiếng Việt, thuật ngữ kỹ thuật kèm đơn vị. Sidebar gồm 6 mục theo thứ tự bên dưới. Trên cùng là nguồn, mã hiển thị an toàn, thời lượng, số kênh, tần số, trạng thái dữ liệu và chế độ. Ưu tiên biểu đồ ở phần nhìn đầu tiên trên màn hình laptop.
- Mỗi biểu đồ ghi rõ nguồn và khoảng thời gian. Phân biệt tín hiệu gốc, đã lọc, mô phỏng nhiễu và đầu vào AI. Màu AD, FTD, CN nhất quán và luôn có nhãn chữ. Nút không khả dụng phải nêu lý do. Lỗi đọc file không hiện traceback lên UI.
- Mỗi phiên giữ riêng bản ghi, tham số nháp, cấu hình đã áp dụng, khoảng xem, trạng thái phát, kết quả suy luận và trạng thái mở nhãn. Khi đổi file, nguồn hoặc bật Blind Demo, dừng phát, xóa kết quả cũ, nhãn, lựa chọn so sánh và liên kết có thể lộ đáp án. Khi đổi cấu hình đã áp dụng, tính lại kết quả phụ thuộc hoặc đánh dấu hết hiệu lực.
- Cache theo nội dung bản ghi, nguồn, phiên bản pipeline, tham số, seed và model/fold tương ứng. Không chia sẻ upload riêng tư qua cache chung. Chỉ đọc file cần dùng, không tải toàn bộ 88 bản ghi vào RAM. Tách logic tính toán khỏi UI. Không chạy huấn luyện hoặc tính lại ICA sau mỗi thao tác kéo biểu đồ.

## 1. Tổng quan và dữ liệu

Chọn người trong dataset, chọn ngẫu nhiên, nạp .set (kèm .fdt nếu file tham chiếu ngoài), chọn Raw/derivatives hoặc dùng EEG mô phỏng có seed. Cấu hình thư mục Data qua biến môi trường hoặc file cấu hình. Tìm theo cấu trúc BIDS, liên kết participants.tsv theo ID, xác minh ánh xạ A/F/C sang AD/FTD/CN từ metadata dự án. Không suy nhãn từ số thứ tự.

Kiểm tra file, thời lượng, sampling rate, kênh thiếu/trùng, giá trị không hữu hạn, kênh phẳng, biên độ và tọa độ điện cực. Chỉ đọc .fdt đúng tên trong thư mục tạm của phiên, từ chối đường dẫn thoát thư mục. Dọn file tạm khi không còn dùng. Dữ liệu hỏng không được suy luận. Nếu chỉ thiếu montage, vẫn cho xem dạng sóng và giải thích giới hạn của Topomap. Chỉ đổi tên điện cực theo bảng ánh xạ đã xác minh.

Vẽ EEG nhiều kênh xếp dọc, chọn kênh hoặc vùng, khoảng 2/5/10/30 giây và thời điểm bắt đầu, zoom/pan. Giữ đơn vị nội bộ rõ ràng, ví dụ V theo MNE, chuyển sang µV đúng một lần khi hiển thị. Hiện cảnh báo khi dùng dữ liệu mô phỏng. Không cung cấp dự đoán bệnh cho tín hiệu mô phỏng.

**Blind Demo** chọn ngẫu nhiên từ các đối tượng có dự đoán ngoài mẫu hoặc checkpoint đúng fold. Ẩn ID gốc, tên file, nhãn, MMSE, thông tin nhóm và đường dẫn trong toàn bộ UI, tooltip, bảng, tải xuống và thông báo. Khóa các đường truy cập có thể lộ nhãn trong phiên demo. Chỉ mở nhãn sau khi ghi nhận dự đoán. Tách chế độ xem lại kết quả có sẵn khỏi chạy suy luận trực tiếp.

## 2. Xử lý DSP

Có hai chế độ độc lập. Thử nghiệm DSP cho phép tùy chỉnh trên bản sao. Dự đoán AI luôn lấy lại đúng nguồn, tham số và thứ tự xử lý lúc train. Nếu model cần Raw mà chỉ có derivatives, khóa suy luận kèm lý do. Không lọc lại dữ liệu đã xử lý theo mặc định.

- Mặc định thí nghiệm Raw theo báo cáo gồm Notch 50 Hz Q=30, Butterworth thông dải 0,5–45 Hz bậc thiết kế 4, CAR, ICA tùy chọn, lấy mẫu lại 250 Hz và ngưỡng đỉnh–đỉnh 150 µV. Có bật/tắt từng khối, chỉnh tham số, Áp dụng, Đặt lại, So sánh và Dùng cấu hình AI. Hiển thị thứ tự thực tế.
- Kiểm tra 0 < f thấp < f cao < fs/2, Notch dưới Nyquist, Q dương, dữ liệu đủ dài để lọc. Dùng SOS và lọc hai chiều offline khi phù hợp. Vẽ biên độ và pha hiệu dụng, phân biệt một lượt và hai chiều. Xử lý chống alias khi giảm mẫu. Không cắt từng khung hiển thị rồi lọc riêng gây lỗi biên.
- ICA chỉ chạy khi được yêu cầu, hiển thị cách chọn thành phần và thành phần bị loại. Nếu chưa có cách tự chọn đã kiểm chứng, cho chọn thủ công hoặc ghi chưa hỗ trợ. Không tự loại thành phần theo số thứ tự. Đánh dấu epoch bị loại và giữ mốc thời gian gốc.
- Hiển thị Raw và sau lọc đồng bộ kênh, thời gian, thang biên độ, PSD và đáp ứng bộ lọc. Báo RMS, đỉnh–đỉnh, công suất quanh 50 Hz, suy hao và tỷ lệ epoch loại. Ghi dải tích phân, đơn vị và chiều so sánh. Khi không đo được trả về “Không đủ dữ liệu”. Với derivatives đã cắt thời gian, chỉ so sánh từng mẫu khi xác minh căn chỉnh.
- Thí nghiệm thêm nhiễu vào bản sao gồm sin 50 Hz, Gaussian, trôi nền và xung mô phỏng chớp mắt. Có seed, biên độ, thời điểm phù hợp, nút xóa nhiễu. Vẽ tham chiếu, đã thêm nhiễu, sau lọc. Đo RMSE, tương quan và SNR so với tham chiếu cùng thời gian, cùng đơn vị và cùng lưới mẫu. Không coi EEG thực chưa thêm nhiễu là tín hiệu sạch tuyệt đối.

## 3. Phổ, Topomap và phát lại

Welch PSD theo kênh hoặc trung bình, STFT có chọn cửa sổ và chồng lấp. Ghi rõ thời lượng phân tích, phân giải và đơn vị. Chọn số mẫu theo fs thực và độ dài có sẵn. Tô màu Delta 0,5–4, Theta 4–8, Alpha 8–13, Beta 13–30, Gamma 30–45 Hz. Tích phân PSD tuyến tính theo Hz, tránh đếm đôi biên. Công suất tương đối chia tổng 0,5–45 Hz. Theta/Alpha là tỷ số công suất, xử lý mẫu số quá nhỏ bằng trạng thái không xác định.

Vẽ 6 Topomap gồm 5 băng và Theta/Alpha, đánh dấu điện cực, thanh màu và đơn vị. Dùng montage đã xác minh. Cùng đại lượng khi so sánh phải dùng cùng thang màu. Không mô tả bản đồ trên da đầu là vị trí tổn thương não.

Thanh phát lại có Play, Pause, bước trước/sau, tua, tốc độ 0,5×/1×/2×/5× và dừng cuối bản ghi. Mặc định khung 4 giây, bước 2 giây. Dùng chung thời điểm cho EEG, vạch STFT, Topomap, năng lượng và điểm AI nếu có. Điều hướng hai chiều giữa timeline và khung đang xem. Không hiển thị dự đoán của khung gần nhất cho khung đã bị loại. Dùng cập nhật định kỳ không khóa UI. Đây là phát lại bản ghi, không phải đo trực tiếp.

## 4. Phân loại AI

- Chọn EEGNet, LR, SVM, RF hoặc chạy tất cả model hợp lệ. Hiển thị nguồn đầu vào, cấu hình, fold, số epoch dùng/loại, thời gian suy luận và phiên bản. Mỗi model lỗi có trạng thái riêng. Chỉ tải model từ nguồn dự án tin cậy, không nhận checkpoint qua UI.
- Trước khi chạy, xác minh tên và thứ tự kênh, đơn vị, fs, bộ lọc, cách tham chiếu, resampling, chuẩn hóa, ngưỡng loại, kích thước và thứ tự trục, thứ tự lớp. Cấu hình dự kiến sau xử lý là 19 × 1000 mẫu ở 250 Hz, bước 500 mẫu. Ưu tiên hợp đồng đã xác minh của model và ghi rõ sai khác với báo cáo.
- Với baseline, dùng đúng bộ trích đặc trưng, thứ tự cột, scaler và bộ phân loại lúc train. Không tự đoán 190 cột. EEGNet dùng eval và inference theo lô. Kiểm tra đầu ra là logits hay xác suất trước khi biến đổi. SVM không có xác suất hợp lệ thì chỉ hiện nhãn/điểm quyết định và không áp dụng soft voting giả.
- Với từng model, lấy trung bình vector xác suất các epoch hợp lệ của một người rồi chọn lớp cao nhất nếu đúng quy trình đánh giá. Không gộp bốn model thành một. Có thanh điểm 3 lớp, bảng so sánh, số model đồng thuận và timeline bấm được để xem lại sóng, PSD, Topomap. Ghi rõ điểm mô hình không phải xác suất mắc bệnh.
- Với người trong dataset, kiểm tra ID nằm trong test và vắng mặt ở train/validation của fold tương ứng. Một checkpoint “best” chung thiếu bằng chứng chia người không đủ cho Blind Demo. Với upload ngoài dataset, không khẳng định chưa từng dùng khi train. Không dùng MMSE, nhãn hoặc ID làm đặc trưng.
- Nút mở nhãn hiện nhãn thật, MMSE nếu có, fold và đúng/sai theo model. Không có nhãn thì không chấm. Integrated Gradients chỉ là tính năng nâng cao khi đã có triển khai kiểm chứng. Đặt cạnh bản đồ công suất và mô tả là đóng góp vào dự đoán.

## 5. So sánh hai đối tượng

Chọn A/B, căn cùng khoảng thời gian hợp lệ, kênh, bộ lọc và thang màu. So sánh dạng sóng, PSD, STFT, Alpha, Theta, Theta/Alpha và dự đoán nếu có. Ghi rõ giới hạn nếu độ dài khác nhau. Hỗ trợ so với thống kê nhóm khi có dữ liệu tính cùng phương pháp. Không dùng số ví dụ làm số đo thực tế.

## 6. Đánh giá mô hình

Đọc kết quả đã lưu. Báo số người thực tế trên 88, số fold, phạm vi thiếu, phân biệt cấp người và cấp epoch. Ưu tiên Macro-F1, Balanced Accuracy, Accuracy, Precision/Recall/F1 từng lớp, ma trận nhầm lẫn có số lượng và tỷ lệ, ROC-AUC OvR nếu đủ điểm và lớp. Tách trung bình ± SD giữa fold khỏi kết quả gộp ngoài mẫu. Có danh sách dự đoán sai, mở lại bản ghi tương ứng ngoài Blind Demo.

So sánh E1 đầu vào tối thiểu, E2 Notch + Bandpass, E3 thêm CAR, E4 thêm ICA, E5 derivatives. Chỉ hiển thị mức cải thiện khi cùng tập người, cùng fold và điều kiện huấn luyện tương ứng. Thiếu thí nghiệm thì ghi chưa có. Không thay bộ lọc lúc suy luận rồi gọi đó là kết quả huấn luyện ablation. Thống kê dataset và các kiểm định chỉ dùng khi có số liệu hợp lệ.

## Hợp đồng tích hợp tối thiểu

Ánh xạ file hiện có vào các trường sau qua adapter, không bắt nhóm huấn luyện đổi cấu trúc thư mục. Ghi bảng ánh xạ và ví dụ đường dẫn trong README.

| Nguồn | Nội dung tối thiểu |
|---|---|
| Dataset | ID, đường dẫn Raw/derivatives, fs, kênh, montage, đơn vị, nhãn nếu có |
| Model | tên, phiên bản, fold, checkpoint, kiến trúc, cấu hình tiền xử lý, lớp theo thứ tự, chuẩn hóa và đặc trưng nếu dùng |
| Chia tập | fold, danh sách train/validation/test theo ID, quy tắc chuẩn hóa ID |
| Epoch | ID, model, fold, thời điểm đầu/cuối, hợp lệ, lý do loại, điểm từng lớp nếu có |
| Kết quả ngoài mẫu | một dòng mỗi người/model/thí nghiệm, fold, nhãn thật, nhãn dự đoán, điểm lớp nếu có |
| Thí nghiệm | ID cấu hình, phiên bản dữ liệu, fold, model, số người và nguồn số liệu |

Khi thiếu tài nguyên, nêu rõ thành phần bị khóa, trường thiếu và cách cung cấp. Cấm điền dữ liệu mẫu vào dashboard thật. CWT, Coherence, XAI và xuất PDF là phần mở rộng sau khi các luồng cốt lõi ổn định.
