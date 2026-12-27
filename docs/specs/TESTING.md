# Kiểm thử, sửa lỗi và nghiệm thu NeuroScope

## Cách làm cho mỗi task

Dùng pytest cho logic, Streamlit AppTest nếu môi trường hỗ trợ và kiểm tra trình duyệt thật cho các thao tác trực quan. Ghi lệnh thực tế trong README. Gợi ý chạy python -m pytest -q, sau đó python -m streamlit run scripts/app.py --server.headless true. Có thể dùng Playwright hoặc công cụ trình duyệt có sẵn. HTTP 200 hoặc import thành công chưa xác nhận giao diện hoạt động.

Khi lỗi, tái hiện bằng mẫu nhỏ nhất, ghi kết quả mong đợi và thực tế, xác định nguyên nhân, thêm test tái hiện, sửa code, chạy lại test lỗi và các nhóm trước. Không xóa test, nới ngưỡng, thay số liệu hay nuốt exception để có PASS. Nếu tiêu chí không áp dụng cho tài nguyên thực, giải thích và ghi giới hạn. Không để bộ kiểm thử cần dữ liệu thật làm hỏng khả năng chạy test độc lập.

Mỗi test có mã, điều kiện, thao tác, kỳ vọng và bằng chứng. Phân biệt PASS, FAIL, SKIP (nêu điều kiện thiếu) và NOT RUN. Mọi số liệu dưới đây là tiêu chí hoặc dữ liệu kiểm thử nhân tạo, không phải kết quả nghiên cứu.

## A — Nạp file và trạng thái

| Mã | Thử nghiệm | Kỳ vọng |
|---|---|---|
| A1 | Mở app khi chưa cấu hình Data, chưa có model | Không sập, nêu cách cấu hình, dùng được EEG mô phỏng có nhãn rõ |
| A2 | Đọc .set thật, cả trường hợp .fdt rời nếu có | Đối chiếu fs, số mẫu, tên kênh, thời lượng và biên độ với đọc trực tiếp bằng MNE |
| A3 | File rỗng, hỏng, thiếu .fdt, tên tham chiếu ra ngoài thư mục | Báo lý do, không đọc file ngoài phiên, không giữ kết quả cũ |
| A4 | Kênh đảo thứ tự, trùng, thiếu, phẳng, NaN/Inf, thiếu montage | Ánh xạ đúng khi có căn cứ, khóa chức năng không hợp lệ |
| A5 | Hai file trùng tên khác nội dung, đổi người, đổi Raw/derivatives, mở phiên thứ hai | Không trộn cache, cấu hình, nhãn, mốc phát hay kết quả |
| A6 | Sóng đã biết biên độ 20 µV, đổi khoảng xem và kênh | Đúng đơn vị, không nhân 10⁶ hai lần, zoom không làm đổi số đo |

## B — DSP và trực quan hóa

Tạo fixture 19 kênh, 500 Hz, 60 giây, seed cố định. Dùng các sin 6, 10, 20 Hz có biên độ khác nhau theo kênh, thêm sin 50 Hz và trôi nền theo từng test. Kiểm tra từng khối riêng, tắt CAR/ICA khi kiểm thử bộ lọc đơn. Giữ bản sao để xác nhận tín hiệu gốc không đổi.

| Mã | Thử nghiệm | Kỳ vọng |
|---|---|---|
| B1 | Sin 10 Hz + 50 Hz, Notch 50 Hz Q=30, cắt 2 giây biên mỗi đầu khi đo | Đo biên độ tại đúng tần số bằng chiếu sin/cos. Suy hao 20 log10(A trước/A sau) tại 50 Hz ≥ 30 dB, thay đổi 10 Hz dưới 1 dB trên fixture |
| B2 | Lọc hai chiều trên tín hiệu đa tần đã biết, so đáp ứng tại các điểm kiểm tra | Đỉnh tương quan gần độ trễ 0, sai số tối đa 1 mẫu ở vùng ổn định. Biên độ hiệu dụng khớp bình phương độ lớn đáp ứng một lượt |
| B3 | Q=0, tần số cắt đảo, vượt Nyquist, bản ghi quá ngắn | Chặn tham số không hợp lệ, thông báo rõ, không trình bày kết quả cũ như kết quả mới |
| B4 | Thêm nhiễu cùng seed, thay seed Gaussian, reset, CAR và resample | Tái lập đúng, reset khôi phục gốc, trung bình kênh sau CAR gần 0, 60 giây ở 250 Hz có 15.000 mẫu |
| B5 | Sin 10 Hz, sin 6 Hz, đoạn phẳng và tín hiệu đổi từ 6 sang 10 Hz ở giây 30 | Đỉnh Welch đúng trong một bin, dải trội đúng, tổng tỷ lệ xấp xỉ 100% với sai số ≤ 1 điểm phần trăm nếu đủ công suất, STFT thể hiện chuyển dải, không chia 0 |
| B6 | Epoch 4 giây bước 2 giây ở 250 Hz trên 60 giây và trên đoạn dưới 4 giây | 29 epoch trước loại, khung cuối 56–60 giây. Đoạn ngắn không sinh dự đoán. Loại khung giữa không dồn lại timeline |
| B7 | Phát, dừng, tua, đổi tốc độ, click timeline, chuyển màn hình, chạy đến cuối | EEG, STFT, Topomap và AI chỉ cùng khoảng, không trượt sau pause, không phát trùng, không chạy quá cuối |
| B8 | So sánh A/B có thời lượng và công suất khác nhau | Không vượt thời lượng, thang màu chung cho cùng đại lượng, không tự chuẩn hóa riêng làm mất khác biệt |
| B9 | So sánh Raw/derivatives, đổi tham số ICA và chạy lại | Không lọc kép mặc định, ghi thành phần loại, không đối chiếu điểm theo thời gian khi chưa căn chỉnh |

## C — AI, đánh giá và chống lộ nhãn

| Mã | Thử nghiệm | Kỳ vọng |
|---|---|---|
| C1 | Manifest thiếu, checkpoint hỏng, sai kênh, thiếu scaler, sai lớp | Khóa đúng model, nêu nguyên nhân, DSP và model khác còn hoạt động |
| C2 | Cố ý cho một ID trùng train/test hoặc validation/test, thiếu fold, chỉ có best.pt | Từ chối đánh giá ngoài mẫu và Blind Demo cho trường hợp không đủ bằng chứng |
| C3 | Dùng hai vector theo thứ tự AD/FTD/CN là (0,8; 0,1; 0,1) và (0,4; 0,4; 0,2), thêm một epoch bị loại | Trung bình đúng (0,6; 0,25; 0,15), dự đoán AD. Đảo thứ tự cột có metadata vẫn ra đúng nhãn. Toàn bộ epoch bị loại thì không dự đoán |
| C4 | Chạy từng model thật trên cùng một mẫu với mã tham chiếu của nhóm và app | Cùng danh sách epoch, cùng nhãn, báo sai số tối đa của điểm. Mục tiêu CPU float32 ≤ 1e-5 cho cùng pipeline và trọng số, điều tra nếu vượt |
| C5 | Thay bandpass ở DSP, thêm nhiễu rồi chuyển AI chuẩn | Đầu vào AI và dự đoán chuẩn không bị thay đổi. Không dùng dữ liệu mô phỏng để sinh kết quả bệnh |
| C6 | Blind Demo, thử chuyển trang, xem tooltip, bảng, tên file, tải xuống, lỗi, sau đó mở nhãn và đổi người | Không lộ thông tin trước khi mở, không mở trước dự đoán, không giữ nhãn người cũ |
| C7 | Kết quả ngoài mẫu có ID trùng, thiếu lớp, thiếu fold hoặc thí nghiệm khác tập người | Không đếm trùng, không ép đủ 88, chỉ tính chỉ số hợp lệ. Tổng ma trận bằng số người hợp lệ. Đối chiếu Macro-F1 và Balanced Accuracy bằng phép tính độc lập |
| C8 | Mất một model khi chạy cả bốn, SVM chỉ có decision function | Nêu số model thành công, không tự biến điểm thành xác suất, không báo đồng thuận sai mẫu số |

Đối tượng giả và vector cố định chỉ dùng trong test logic. Không báo C4 đạt bằng mock. Với model thật, ghi ID đã ẩn danh trong báo cáo nội bộ sau khi kết thúc Blind Demo, fold và phiên bản. Không đưa nhãn hay MMSE vào tensor.

## D — Kiểm thử cuối và minh chứng

1. Tạo phiên sạch theo README. Chạy suite đầy đủ, kiểm tra lệnh khởi động ở thư mục gốc và đường dẫn có khoảng trắng. Ghi số pass/fail/skip và mã thoát.
2. Mở cả 6 trang ở 1366 × 768 và 1920 × 1080. Kiểm tra chữ tiếng Việt, nhãn trục, thanh màu, cuộn, nút bấm, biểu đồ che nhau, lỗi console và log Python. Lưu ảnh 6 trang và ảnh trước/sau khắc phục lỗi giao diện quan trọng. Nếu thiếu trình duyệt, chạy AppTest và ghi rõ phần chưa xem trực tiếp.
3. Chạy kịch bản demo liền mạch hai lần liên tiếp, đổi đối tượng, thử file lỗi rồi quay lại file tốt. Đo thời gian mở file, áp dụng DSP, cập nhật khung, suy luận và mức RAM nếu đo được. Ghi cấu hình máy, phân biệt lần đầu và lần có cache. Điều tra thao tác khiến app treo, kết quả cũ hoặc RAM tăng liên tục.
4. Thử khi không có Internet, thiếu model, thiếu Data. Đảm bảo demo DSP dự phòng hoạt động, không dùng hình hoặc số liệu dựng sẵn để thay kết quả thật.
5. TEST_REPORT.md cần có môi trường, lệnh đã chạy, bảng mã test/kỳ vọng/thực tế/trạng thái/bằng chứng, nhật ký lỗi/nguyên nhân/cách sửa/test hồi quy, tài nguyên thiếu và kết luận theo từng task. Không ghi PASS cho thao tác chưa thực hiện.

## Kịch bản đưa vào DEMO.md

| Thời điểm | Thao tác chính |
|---|---|
| 0:00–0:45 | Chọn ngẫu nhiên một người đủ điều kiện, bật ẩn nhãn, xem chất lượng |
| 0:45–2:30 | Xem EEG, thêm nhiễu 50 Hz vào bản sao, bật Notch, quan sát đỉnh phổ và suy hao |
| 2:30–3:30 | Xóa nhiễu mô phỏng, xem trước/sau lọc, đáp ứng bộ lọc và chỉ số |
| 3:30–4:30 | Play, pause, tua, đối chiếu STFT và Topomap tại cùng thời điểm |
| 4:30–5:45 | Chuyển cấu hình AI chuẩn, chạy model, chọn epoch, mở nhãn thật |
| 5:45–6:45 | So sánh hai người, quan sát Alpha và Theta/Alpha |
| 6:45–7:30 | Mở ma trận nhầm lẫn, trường hợp sai và hiệu quả DSP nếu có thực nghiệm |

Chuẩn bị bản ghi thật dự phòng nếu có. Khi thiếu model, chỉ trình diễn DSP hoặc xem lại kết quả có nguồn đã lưu kèm nhãn “Kết quả đã tính trước”. Khi thiếu cả bản ghi, chỉ chạy thí nghiệm tín hiệu mô phỏng. Không hứa giảng viên sẽ thấy dự đoán đúng.
