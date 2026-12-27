NeuroScope — Định hướng thiết kế giao diện
1. Mục tiêu và tài liệu áp dụng
Thiết kế một ứng dụng nghiên cứu EEG có giao diện sáng, tối giản, hiện đại, dễ quan sát khi chiếu lên màn hình bảo vệ đồ án. Tham khảo tinh thần thị giác của ảnh mẫu cửa hàng Apple: khoảng trắng rộng, chữ rõ, phân cấp nội dung tốt, ít màu và các nhóm nội dung được sắp xếp mạch lạc.

Xây dựng nhận diện riêng cho NeuroScope. Không sao chép nguyên bố cục trang mẫu, logo, sản phẩm, hình quà tặng, khu vực điều hướng thương mại, nội dung quảng cáo hay tài sản thương hiệu. Ảnh mẫu chỉ để định hướng phong cách, không sử dụng làm nền hoặc thành phần hiển thị trong app.

Nếu có ảnh docs/specs/design_reference.webp (hoặc .png, .jpg), mở và xem trước khi thiết kế. Nếu không có, dùng mô tả trong file này và tiếp tục triển khai.

Đọc cùng Plan.md, APP_SPEC.md và TESTING.md. File này bổ sung yêu cầu về UI/UX và nghiệm thu giao diện; không thay đổi đặc tả DSP, AI hay kế hoạch 4 task. Khi cần lựa chọn giữa trang trí và độ rõ của biểu đồ, ưu tiên độ rõ và tính tương tác.
2. Hệ thống thiết kế
Thành phần	Định hướng
Nền ứng dụng	#F6F7F9 (xám ánh xanh rất nhạt)
Nền biểu đồ và khối nội dung	#FFFFFF
Chữ chính	#17212B
Chữ phụ	#526172
Màu chủ đạo	#126B80 (xanh teal đậm)
Màu nhấn	#2463A8 (xanh lam)
Viền	#E1E6EB
Tích cực / cảnh báo / lỗi	Xanh lá / hổ phách / đỏ, kèm nhãn và biểu tượng
Font	System UI, Segoe UI, sans-serif; hỗ trợ tiếng Việt, không phụ thuộc font CDN
Chữ	Tiêu đề trang 32–40 px, tiêu đề khu vực 20–24 px, nội dung 14–16 px
Bo góc	12–18 px cho khối lớn, 8–10 px cho điều khiển
Khoảng cách	Nhất quán theo bội số 4 hoặc 8 px; 20–32 px giữa khu vực chính
Dùng một hệ thống theme chung và màu nhất quán giữa Streamlit, Plotly, Matplotlib. Không lạm dụng gradient, glassmorphism, animation, đổ bóng đậm, thẻ nổi và icon trang trí. Giữ độ tương phản dễ đọc. Biểu đồ là trọng tâm, màu trang trí không cạnh tranh với dữ liệu.
3. Bố cục và điều hướng
- Desktop: sidebar mảnh, có tên NeuroScope, sáu mục điều hướng theo APP_SPEC.md và mục đang chọn rõ ràng. Có thể thu gọn để tăng diện tích biểu đồ. Đầu nội dung chỉ giữ tiêu đề trang, nguồn EEG hiện tại, trạng thái, hành động chính. Dùng điều hướng có sẵn của Streamlit nếu đủ đáp ứng; không dựng một hệ thống frontend riêng chỉ để mô phỏng trang mẫu.
- Trang Tổng quan: trình bày gọn một tiêu đề lớn, mô tả chức năng bằng một câu, hành động chọn bản ghi hoặc upload, minh họa sóng EEG/Topomap thực khi đã có dữ liệu và được gắn nhãn rõ. Bên dưới có các thẻ điều hướng chức năng (DSP, Phổ & Topomap, AI, So sánh, Đánh giá). Thẻ phải dẫn đến trang thật. Không sao chép thanh sản phẩm hay hero của ảnh mẫu.
- Các trang phân tích: dùng bố cục làm việc theo dữ liệu. Thanh trạng thái gọn, bộ điều khiển ở đầu trang hoặc bên trái nội dung, khu biểu đồ chiếm phần lớn diện tích. Tránh hero lớn lặp lại ở mọi trang.
- Màn hình hẹp: cho phép thu gọn sidebar, xếp các cột thành một cột khi cần. Không để biểu đồ, legend, nút hoặc bảng bị cắt. Không yêu cầu cuộn ngang toàn trang; bảng rộng có thể cuộn trong vùng riêng.
- Giữ vị trí và nhãn của thao tác chính nhất quán. Dùng tiếng Việt ngắn gọn, kèm thuật ngữ khoa học quen thuộc.
4. Thiết kế sáu màn hình
Trang	Nội dung ưu tiên trên phần nhìn đầu tiên	Bố cục đề xuất
Tổng quan	Chọn nguồn, tình trạng dữ liệu, bắt đầu phân tích	Tiêu đề gọn, nhóm nút nguồn, thông số bản ghi, dạng sóng xem trước, lối tắt chức năng
Xử lý DSP	Tác dụng bộ lọc và thêm nhiễu	Tham số có tổ chức, biểu đồ Raw/Filtered song song cùng thang, thẻ chỉ số nhỏ, đáp ứng lọc và PSD phía dưới
Phổ & Topomap	Năng lượng dải tần, STFT và phân bố trên da đầu	EEG và PSD ở vùng lớn, STFT có timeline, lưới Topomap 3×2 hoặc 2×3 và điều khiển Play/Pause dùng chung
Phân loại AI	Trạng thái model, kết quả mức người và theo epoch	Nút chạy, 3 thanh điểm lớp, số epoch, fold, thời gian suy luận, timeline và bảng đối chiếu
So sánh	Khác biệt A/B	Hai cột cân xứng, cùng đơn vị, cùng thang màu cho bản đồ tương ứng, biểu đồ phổ chồng nếu phù hợp
Đánh giá	Chỉ số chính và chất lượng thực nghiệm	Macro-F1/Balanced Accuracy cấp người, bảng mô hình, confusion matrix, ROC và thí nghiệm DSP khi có đủ tài nguyên
Ở trang AI, thông báo rõ điểm dự đoán của mô hình và phạm vi nghiên cứu; không trình bày như kết luận chẩn đoán. Khi thiếu model hoặc kết quả, hiển thị trạng thái thiếu tài nguyên, hướng dẫn ngắn và các phần có thể sử dụng. Ở Blind Demo, tuân thủ quy định không lộ nhãn trên mọi trang.
5. Biểu đồ và tương tác
- Plotly dùng theme sáng, đơn vị và nhãn trục rõ, lưới nhạt, tooltip gọn, zoom/pan hữu ích. Không dùng dữ liệu trang trí thay biểu đồ khoa học.
- EEG trước/sau phải có cùng khoảng thời gian và thang biên độ khi đối chiếu. Không giảm độ phân giải dữ liệu tính toán chỉ vì cắt bớt điểm vẽ.
- PSD và STFT có chú thích dải tần, trục và thanh màu. Topomap giữ nguyên tọa độ điện cực đã xác minh và thanh màu có đơn vị. Dùng màu thích hợp cho đại lượng tuần tự, cùng thang màu khi so sánh.
- Màu lớp gợi ý AD #B4533C, FTD #7357AA, CN #24765B. Dùng nhãn lớp cùng màu để người khó phân biệt màu vẫn đọc được.
- Điều khiển có giá trị và đơn vị, phân biệt tham số nháp với tham số đã áp dụng. Có phản hồi đang xử lý, thành công, lỗi, nút bị khóa kèm lý do. Không tạo nút chỉ để trang trí.
- Ưu tiên điều khiển native, theme công khai, CSS giới hạn trong vùng đã biết. Tránh CSS phụ thuộc mạnh vào cấu trúc nội bộ Streamlit, script chèn không cần thiết hoặc thư viện bên ngoài qua CDN. App phải chạy được khi demo offline.
- Không hiển thị logo bên thứ ba hay tài sản trong ảnh tham khảo. Biểu tượng đơn giản và biểu đồ được tạo từ EEG thực hoặc từ dữ liệu mô phỏng có ghi nhãn là đủ.
6. Nghiệm thu giao diện trong 4 task hiện có
- Task 1: dựng bộ màu, kiểu chữ, sidebar, bố cục tổng quan và trạng thái trống/lỗi. Mở app trong trình duyệt, xác nhận điều hướng sáu mục, nhập liệu và tải bản ghi có phản hồi.
- Task 2: hoàn thiện DSP, biểu đồ, Topomap, Playback và đối chiếu A/B theo bố cục trên. Kiểm tra đồng bộ tương tác, đơn vị, độ rõ và khung nhìn.
- Task 3: hoàn thiện trạng thái AI, bảng điểm, timeline, Blind Demo và dashboard theo cùng theme. Kiểm tra khi thiếu tài nguyên và khi có suy luận thật; không tô màu hoặc đưa thông tin làm lộ nhãn.
- Task 4: kiểm tra lại sau khi tích hợp. Lưu ảnh chụp cả sáu trang tại 1366×768 và kiểm tra thêm 1920×1080; thử cửa sổ hẹp khoảng 900 px. Kiểm tra tiếng Việt, độ tương phản, chú thích, khoảng cách, tràn nội dung, thao tác bàn phím, trạng thái loading/lỗi và mọi nút. Sửa các lỗi tìm thấy, chạy kiểm thử hồi quy và lưu bằng chứng sau khi sửa.
Bổ sung mục “UI/UX” vào TEST_REPORT.md, liệt kê kích thước màn hình, trang kiểm tra, phát hiện, cách sửa, trạng thái và đường dẫn ảnh. Không tự nhận giao diện đã được kiểm tra nếu chỉ đọc code hoặc chưa mở trình duyệt. Nếu môi trường thiếu công cụ chụp ảnh, ghi rõ phần chưa xác minh rồi hoàn thành các kiểm tra còn khả thi.

Kết quả cuối cùng cần có phong cách sáng, gọn, nhất quán, có nhận diện EEG riêng, và đủ không gian cho biểu đồ chuyên môn khi bảo vệ.
## Cập nhật triển khai 26/12/2026

Bảng màu và kích thước dưới đây thay các giá trị cũ tương ứng theo yêu cầu rà soát. Nguồn thiết lập là .streamlit/config.toml, theme.css, plots.py và ai.py.

- Nền #F5F5F7, bề mặt #FFFFFF, chữ #1D1D1F, phụ #606066 để dễ đọc khi chiếu, viền điều khiển #D2D2D7, nhấn #0066CC. Nhận diện riêng gồm năm vạch sóng. Không phụ thuộc font ngoài.
- Sidebar thu gọn native, khi mở rộng tối đa 218 px. Tổng quan đặt chọn nguồn cạnh tiêu đề, thông số gọn, chọn vùng và sóng trên cùng bề mặt. Trang DSP giữ cùng thang biên độ. Sóng tham chiếu xanh lam, sau lọc xanh lục, nhiễu nâu đỏ.
- Playback có bước 1/2/4/8 giây và ô tua độc lập. Sóng và STFT theo kênh được ghi tên. Với lựa chọn trung bình, chỉ PSD lấy trung bình công suất. Bản đồ có thanh màu riêng, so sánh A/B dùng chung giới hạn cho từng đại lượng.
- Phân loại AI và Đánh giá có công tắc AI Preview, mặc định tắt. Trong Preview, thay thông tin bản ghi bằng cảnh báo minh họa. Giữ màu AD/FTD/CN và chú thích chữ, băng xám là epoch loại. Không đưa dữ liệu Preview vào bảng thật hoặc Blind Demo.
- Kiểm tra 1366 × 768, 1920 × 1080 và 900 × 820, xác nhận trục phần trăm, tiêu đề, số đếm trong từng ô ma trận, ROC cùng hàng và nhãn Balanced Accuracy. Xem ảnh trong evidence/review và evidence/D-* tính từ gốc repo.
