# Kế hoạch triển khai NeuroScope

Phạm vi là phần 5 của đồ án DSP. Đầu ra là ứng dụng Streamlit chạy cục bộ và bằng chứng kiểm thử. Làm tuần tự 4 task lớn, mỗi task tạo ra một luồng có thể chạy được. Các mục bên trong là tiêu chí nghiệm thu, không phải các lượt xin duyệt.

Đọc [APP_SPEC.md](APP_SPEC.md) để biết hành vi và [TESTING.md](TESTING.md) để biết cách kiểm chứng. Bộ tài liệu này có thể nằm ở bất kỳ thư mục con nào của dự án. Đường dẫn mã nguồn dưới đây tính từ gốc dự án và có thể điều chỉnh theo cấu trúc hiện hữu.

## Quy tắc làm việc

- Đọc AGENTS.md áp dụng cho các file liên quan. Khảo sát mã, notebook, dữ liệu, cấu hình môi trường và mô hình sẵn có trước khi viết mới. Tận dụng module của nhóm, không sao chép logic DSP hoặc trích đặc trưng khác với bản huấn luyện.
- Tạo PROGRESS.md cạnh Plan.md nếu chưa có. Ghi vị trí gốc dự án, lệnh chạy, phiên bản môi trường, đường dẫn tương đối đến tài nguyên, trạng thái 4 task và việc tiếp theo. Đọc lại khi tiếp tục. Không đánh dấu xong chỉ dựa vào ghi chú cũ.
- Mỗi lần chỉ có một task đang thực hiện. Sau khi code, chạy test liên quan, mở app kiểm tra nếu có UI, sửa lỗi, chạy lại và hồi quy. Cập nhật bằng chứng rồi tự chuyển task, không chờ người dùng duyệt.
- Dùng TODO, DOING, PASS, PARTIAL, BLOCKED. PARTIAL khi đã chạy được một phần nhưng thiếu kiểm chứng, BLOCKED khi không thể tiến thêm trong task. Nếu thiếu tài nguyên ngoài dự án, ghi cụ thể và tiếp tục các phần độc lập. Quay lại kiểm tra trước khi kết thúc. Lỗi code do mình gây ra phải tiếp tục sửa.
- Không sửa dữ liệu, nhãn, trọng số, fold hay kết quả nghiên cứu gốc. Không tự huấn luyện, tải cả dataset, dùng dịch vụ bên ngoài hoặc tạo Git repo. Được tạo môi trường riêng và cài phụ thuộc dự án khi cần. Dùng CPU làm mặc định cho app.

## Task 1 — Nạp EEG và dựng ứng dụng chạy được

Khảo sát thứ đã có, lập bảng tài nguyên thật và phần còn thiếu. Tạo entry point, cấu hình đường dẫn, điều hướng 6 màn hình, trạng thái phiên và trang tổng quan. Hoàn thiện nạp Raw, derivatives, upload và dữ liệu mô phỏng theo đặc tả. Cài cơ chế ẩn nhãn và xóa trạng thái cũ ngay từ đầu.

**Đầu ra** gồm app chạy cục bộ, hướng dẫn cài/chạy tối thiểu, bộ đọc EEG, kiểm tra chất lượng và fixture có thể tái tạo. Các trang chưa triển khai hiển thị trạng thái rõ ràng.

**Nghiệm thu** bằng nhóm A của TESTING.md. Chạy được từ phiên mới, xem đúng đơn vị và đổi bản ghi an toàn. Kiểm thử ít nhất một file .set thật khi có. Nếu chưa có, báo rõ phần đọc dữ liệu thực chưa được nghiệm thu.

## Task 2 — Hoàn thiện phần DSP và trực quan hóa tương tác

Triển khai màn hình 2, 3 và 5 theo APP_SPEC.md. Dùng chung một nguồn tín hiệu và trục thời gian cho EEG, phổ, bản đồ và phát lại. Hoàn thiện thí nghiệm thêm nhiễu, đối chiếu hai người, cache và kiểm soát bộ nhớ. Tạo sẵn giao diện dữ liệu theo epoch để AI dùng ở task sau.

**Đầu ra** gồm chuỗi xử lý độc lập với Streamlit, các biểu đồ có đơn vị, chế độ phát lại và so sánh. Có thể demo đầy đủ phần DSP khi chưa có model.

**Nghiệm thu** bằng nhóm B và hồi quy A. Lưu hình trước/sau cùng số đo trên cùng một mẫu. Kiểm tra trực tiếp thay đổi tham số, tua, dừng, reset và đổi nguồn. Không dùng một ảnh tĩnh để thay thế tương tác.

## Task 3 — Tích hợp AI, Blind Demo và kết quả thực nghiệm

Kết nối đúng pipeline của từng model, chọn fold phù hợp, suy luận theo lô, tổng hợp theo người. Hoàn thiện màn hình 4 và 6, đồng bộ epoch với màn hình 3. Thêm chức năng mở nhãn và truy vết lỗi dự đoán. Viết tài liệu ánh xạ đầu vào thực tế nếu cấu trúc file nhóm cung cấp khác đặc tả.

**Đầu ra** gồm bộ nạp model, adapter cho EEGNet, LR, SVM, RF, bảng kết quả ngoài tập huấn luyện và kiểm tra thiếu tài nguyên. Nếu thiếu model, hoàn thành luồng UI, hợp đồng dữ liệu, test bằng đối tượng giả trong test và chỉ rõ file còn thiếu. Không dùng đối tượng giả trong app.

**Nghiệm thu** bằng nhóm C và hồi quy A–B. Phân biệt ba việc đã kiểm thử giao diện, đã chạy suy luận thật và đã xác minh đánh giá ngoài tập huấn luyện. Chỉ PASS toàn task khi đủ các luồng bắt buộc với tài nguyên thật.

## Task 4 — Kiểm thử toàn hệ thống, sửa lỗi và bàn giao demo

Chạy nhóm D cùng toàn bộ A–C từ phiên sạch. Kiểm tra trình duyệt, lỗi console, biểu đồ, hiệu năng, trường hợp lỗi và việc đổi đối tượng liên tục. Sửa nguyên nhân, bổ sung test hồi quy cho từng lỗi. Rà lại các mục PARTIAL và BLOCKED.

**Đầu ra bàn giao**

- README hoặc mục riêng trong README hiện có với lệnh cài, cấu hình, chạy app, chạy test và cách cung cấp dữ liệu/model.
- DEMO.md với kịch bản 6–8 phút theo TESTING.md, mẫu dự phòng và cách xử lý khi thiếu tài nguyên.
- TEST_REPORT.md và thư mục bằng chứng chứa kết quả, hình giao diện đã ẩn thông tin nhận dạng và giới hạn thực tế.
- PROGRESS.md cập nhật 4 task, đường dẫn và lệnh tiếp tục. Nếu còn thiếu tài nguyên, ghi rõ cần file nào, đặt ở đâu và lệnh nào để xác minh lại.

**Điều kiện kết thúc** là chạy lại toàn bộ phần có thể kiểm tra, không còn lỗi có thể tự xử lý, trạng thái và bằng chứng khớp nhau. Chỉ gọi bản demo đầy đủ khi đã thử trên EEG thật và model thật theo đúng fold. Bản demo DSP riêng phải được ghi đúng phạm vi.
