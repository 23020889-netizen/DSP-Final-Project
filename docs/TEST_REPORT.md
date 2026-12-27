# NeuroScope · Nghiệm thu ngày 27/12/2026

Các liên kết trong `evidence/` trỏ tới ảnh và log kiểm thử trên máy thực hiện. Các lệnh kiểm thử trong [hướng dẫn NeuroScope](NEUROSCOPE.md) tạo lại bằng chứng cho lần chạy mới.

## Đồng bộ mã nhóm 149aacf · 27/12/2026

[Pytest](../evidence/149aacf/pytest.log) đạt **66 test**, bỏ qua C4 do thiếu `models/reference.json` của adapter tùy chọn, loại hai test có huấn luyện mô hình trên dữ liệu tổng hợp. Thời gian 44,84 giây. Chạy lại từ gốc repo trong môi trường NeuroScope bằng `python -m pytest -v -rs -k 'not reproduces_the_seed_ensemble'`.

| Phạm vi | Kết quả và giới hạn |
|---|---|
| [Đối chiếu mã nhóm](../evidence/149aacf/merge-review.log) | Giữ nguyên báo cáo Word và sơ đồ PowerPoint. Bốn notebook giữ nguyên nội dung của nhóm và được chuyển vào notebooks/. Đặt DSP_PROJECT_DIR về gốc repo khi mở notebook. |
| [Trọng số và đầu vào](../evidence/149aacf/scores.log) | Đã kiểm tra 10 checkpoint HyperBrainNet với tensor kiểm thử. Mỗi checkpoint có 3 seed nhánh I và 5 seed mỗi trục nhánh II. Đặc trưng qua adapter khớp với pipeline cache trên dữ liệu tổng hợp. |
| EEG thật | Chỉ dùng sub-010. Chỉ số lọc Raw khớp bảng tham chiếu. Derivatives giữ 638/639 epoch. Bốn mô hình ba lớp cho điểm khớp CSV với sai số tuyệt đối tối đa 0,0000414. HyperBrainNet dự đoán CN với điểm 0,5380, nhãn thật AD. AD/CN cũng cho CN, chưa có điểm nhị phân theo người để đối chiếu. |
| Kết quả đã lưu | Từ dự đoán ngoài mẫu 5 fold trên 88 người, HyperBrainNet đạt Accuracy 68,18%, Balanced Accuracy 68,02%, Macro-F1 67,47% và AUC OvR 0,8646. Bảng đối chứng Raw DSP với Derivatives và bảng đa giao thức lấy từ JSON riêng. Không chạy lại quá trình huấn luyện hoặc đánh giá chéo. |
| Giao diện | [Chromium](../evidence/149aacf/browser-live.log) kiểm tra DSP nhóm, hai bài toán AI, kết quả đã tính trước, Blind Demo và bốn mục Đánh giá tại 1366 × 768, 1920 × 1080 và 900 × 820. [AI Preview](../evidence/149aacf/preview.log) chạy riêng. [Windows trả HTTP 200](../evidence/149aacf/windows.txt) trên cổng 8501. |

Xem ảnh [suy luận](../evidence/149aacf/live-1366.png), [ngoài mẫu](../evidence/149aacf/evaluation-1366.png), [đối chứng DSP](../evidence/149aacf/paired-900.png), [đa giao thức](../evidence/149aacf/protocols-1366.png) và [nhị phân](../evidence/149aacf/binary-1920.png). Tái kiểm bằng `bash scripts/smoke.sh check_group` với [mẫu công khai](NEUROSCOPE.md).

## Lịch sử tích hợp DSP và checkpoint của nhóm · 26/12/2026

**59 đạt, 1 bỏ qua, 0 lỗi** trong 35,68 giây với [pytest](../evidence/group-suite.log). A2 so khớp EEG thật với MNE. C4 của adapter manifest cũ thiếu `models/reference.json`. Bộ [test riêng cho mã nhóm](../tests/test_research.py) dùng trọng số thật, không huấn luyện.

| Phạm vi | Kết quả |
|---|---|
| Raw sub-010 | Suy hao 49–51 Hz và các chỉ số SNR sau Notch + Bandpass khớp `dsp_metrics_88subjects.csv` trong sai số 1e-5. Bản mô phỏng seed 42 có cảnh báo FastICA chưa hội tụ. |
| Derivatives sub-010 · fold 0 | 19 kênh, 500 Hz, 640.860 mẫu, 638/639 epoch. LR, SVM, RF khớp mã trích đặc trưng và predict_proba trực tiếp ở từng epoch giữ và trung bình cấp người với sai số tuyệt đối ≤ 1e-5. Điểm cấp người khớp CSV ở 4 chữ số thập phân. |
| HyperBrainNet | Chạy kiểm tra kích thước và điểm hữu hạn trên 10 checkpoint bằng tensor kiểm thử. Trên EEG thật chỉ thử sub-010 ở fold 0. Bản ba lớp một seed cho FTD, bản lưu nhiều seed cho CN, nhãn AD. Chưa có tham chiếu độc lập một seed. Chế độ AD/CN cho CN. |
| Bảng lưu sẵn | Đối chiếu 352 dòng của 4 model trên 88 người với bảng tổng hợp. Accuracy, Balanced Accuracy, Macro-F1 khớp khi làm tròn, AUC OvR lệch không quá 0,0005. Không chạy lại huấn luyện hoặc cross-validation. |
| Trình duyệt | [Luồng thực trên cổng 8501](../evidence/group-live-browser.log), [Windows HTTP 200](../evidence/group-windows.txt), [Preview](../evidence/check_preview.log), [DSP thử nghiệm](../evidence/check_science.log). Kiểm tra ảnh và tràn ngang tại 1366 × 768, 1920 × 1080 và 900 × 820. |

Ảnh trên máy gồm [DSP](../evidence/group/dsp-1366.png), [suy luận](../evidence/group/live-1366.png) và [đánh giá](../evidence/group/evaluation-1366.png). Tái kiểm bằng `python -m pytest -v -rs` và `bash scripts/smoke.sh check_group` sau khi đặt mẫu như [hướng dẫn](NEUROSCOPE.md).

## Lịch sử trước khi nối checkpoint

**51 PASS, 2 SKIP, 0 FAIL, exit 0** trong 20,79 giây. [Log cuối](../evidence/review/final.txt) của lệnh `python -m pytest -v -rs` từ gốc bằng .venv hiện tại. A2 thiếu bản ghi thật. C4 thiếu model, mã nhóm và reference.json. Không có số liệu độ chính xác nghiên cứu. Không dùng GPU hoặc huấn luyện.

| Task | Kết luận | Chứng cứ |
|---|---|---|
| 1 · Backend | PASS trong phạm vi tín hiệu tổng hợp và hợp đồng | [Kiểm kê vào/ra và đơn vị](BACKEND_VALIDATION.md), [test mới](../tests/test_review.py) |
| 2 · UI | PASS với 6 trang × 3 kích thước và playback đã thử | [Log D](../evidence/check_d.log), bảng UI/UX bên dưới |
| 3 · Tích hợp | PARTIAL. Adapter, CSV/JSON, AI Preview hoạt động trên fixture. Chờ DSP và artifact chính thức | [Hợp đồng](INTEGRATION.md), [test tích hợp](../tests/test_integration.py) |
| 4 · Hồi quy | PASS cho demo DSP và Preview trên CPU. A2 và C4 vẫn SKIP | [pytest](../evidence/review/final.txt), [log trình duyệt](../evidence/check_science.log) |

[Máy chủ 8501](../evidence/review/live.log) đã được kiểm tra bằng [Chromium](../evidence/review/live-browser.txt) và [curl.exe từ Windows](../evidence/review/windows.txt) trả HTTP 200 ngày 26/12/2026.

## So khớp giao diện và backend

Từng lệnh dưới đây được chạy bằng Bash từ gốc repo, máy chủ cục bộ riêng cổng 8504, 8506 hoặc 8507. Mỗi script kết thúc với mã 0. Các ảnh có điểm đều từ Preview. Không có EEG thật trong thử nghiệm.

| Lệnh và điều kiện | Kỳ vọng và thực tế | Minh chứng |
|---|---|---|
| `bash scripts/smoke.sh check_d` | 18 lượt mở đúng khung, không tràn chiều ngang. Hai lượt seed 43 và 72 qua phát, dừng, tua bằng phím, 5×, dừng ở 56–60 s, chuyển trang, tệp hỏng rồi nạp lại cùng tên | [Log](../evidence/check_d.log) và [máy chủ](../evidence/check_d-server.log) |
| `PORT=8506 bash scripts/smoke.sh check_science` | O1, O2 bắt đầu 5 s, mỗi kênh 1.000 mẫu. Điểm O1 đầu tiên 13,4493 µV bằng backend. Q=0 bị từ chối. Nhiễu 50 Hz biên độ 18 µV, Q=25, kênh O1, đoạn 6–11 s cho suy hao 55,4 dB đúng theo tỷ số tích phân trước/sau của cả chuỗi | [Log](../evidence/check_science.log), [chọn vùng](../evidence/review/channels.png), [lỗi](../evidence/review/invalid-q.png), [nhiễu](../evidence/review/noise.png) |
| Cùng script, sau reset | Bước 4 s, tua 17 s. EEG trùng mẫu 4250 ở 250 Hz, STFT bắt đầu đánh dấu 17 s, Δf 0,25 Hz với Hann 4 s chồng 75%. Theta/Alpha 0,0611 đúng theo PSD O1. Đổi tốc độ và rời trang lúc phát, nạp seed 101, quay về 0–4 s, dừng | [Ảnh đồng bộ](../evidence/review/synced.png) |
| Cùng script, A/B | Seed 101 và 29, O2 đoạn 10–20 s. Alpha/Theta tương ứng 114 và 3,97 µV², 92,8 và 3,87 µV² khớp kết quả Python theo độ chính xác hiển thị | [Ảnh A/B](../evidence/review/compare.png) |
| `PORT=8507 bash scripts/smoke.sh check_preview` | Đổi EEGNet sang SVM, khung 16 s bị loại không có điểm. Xác nhận ô 9 và 75%, ma trận cùng hàng ROC, 4 chỉ số RF bằng ai.metrics trên bảng Preview. Tắt Preview xóa đồ thị minh họa, nút chạy thật vẫn khóa | [Log](../evidence/check_preview.log), [epoch loại](../evidence/review/rejected-1366.png) |
| `bash scripts/smoke.sh check_files` | Từ chối rỗng, NaN, thiếu tệp rời. Nạp đúng .fdt và kiểm mẫu derivatives trước/sau bằng nhau. Bản 0,5 s khóa phát, đổi liên tục 6 trang không sập | [Log](../evidence/check_files.log), [bản ngắn](../evidence/review/short.png) |

## Ảnh trước và sau

| Màn hình | Trước | Sau |
|---|---|---|
| Tổng quan | [Cũ](../evidence/review/before/D-1366-1.png) | [Mới](../evidence/D-1366-1.png) |
| DSP | [Cũ](../evidence/review/before/D-1366-2.png) | [Mới](../evidence/D-1366-2.png) |
| Phổ | [Cũ](../evidence/review/before/D-1366-3.png) | [Mới](../evidence/D-1366-3.png) |
| AI | [Cũ](../evidence/review/before/D-1366-4.png) | [Preview](../evidence/review/AI-1366.png) |
| So sánh | [Cũ](../evidence/review/before/D-1366-5.png) | [Mới](../evidence/D-1366-5.png) |
| Đánh giá | [Cũ](../evidence/review/before/D-1366-6.png) | [Preview](../evidence/review/dashboard-1366.png) |

## Lỗi đã xử lý trong lần rà soát

- [Test ban đầu](../evidence/review/reproduced.txt) tái hiện CAR một kênh, tham số âm, Q không hữu hạn, seed lỗi, bậc không nguyên, biên STFT và kiểm tra kiểu dữ liệu. Bổ sung kiểm tra trước khi gọi SciPy, mặc định tắt CAR một kênh, từ chối đơn vị khai báo khác µV, dữ liệu phức và kích thước phân số.
- Rút gọn sóng theo cụm từng bỏ qua đuôi không chia hết. Giữ cực trị và mẫu cuối. Thang chung của hai bản đồ chỉ lấy giá trị hữu hạn. Tách spectral.py và topography.py ra khỏi UI. Thử với sin chuẩn, tham chiếu Butterworth độc lập và đảo thứ tự kênh.
- Cache session ràng buộc theo bản ghi và cấu hình. Không lặp lại STFT toàn bản khi chỉ đổi khung. Đổi bản ghi xóa ảnh, trạng thái phát và điểm. Loại việc vừa đặt default vừa ghi session_state cho kênh. Thay cách ép kiểu JSON trước khi điền ô trống để giải quyết cảnh báo pandas.
- Thanh bên hẹp từng ép logo và ngắt dòng do padding lồng nhau. [Trước](../evidence/review/sidebar-before.png) và [sau](../evidence/review/home.png). Thêm lề cho [trục bị cắt](../evidence/review/axis-before.png), kiểm [trục mới](../evidence/review/AI-900.png). Dùng nhãn ô có sẵn số đếm và tỷ lệ thay cho customdata không hiển thị, chuyển ROC vào đúng cột. [Trước](../evidence/review/matrix-before.png) và [sau](../evidence/review/dashboard-900.png).
- Bộ kiểm thử không tìm được O1 trong danh sách ảo khi chỉ tìm option chưa hiển thị. Đã dùng thao tác gõ tên kênh rồi chọn, giữ nguyên phép so sánh mẫu. Bộ định dạng Black bị treo khi thoát trong sandbox. Đã dừng tiến trình này và kiểm thử lại mã đã định dạng.

## Hiệu năng, phạm vi và việc còn chờ

[Đo riêng backend](../evidence/review/perf.txt) với tín hiệu 10 phút 19 kênh mất 515,93 ms cho DSP, 0,021 ms khi đọc cache, 299 epoch và RSS sau xử lý 193,3 MiB. [Chromium](../evidence/check_d.log) mở phiên lạnh 6,19 s, thêm nhiễu 0,91 và 1,35 s, bước khung 0,55 và 0,56 s gồm 0,5 s đợi của test. RSS máy chủ sau hai lượt 321 và 326 MiB, sau khôi phục tệp 325 MiB. Đây là số đo tại máy thử, chưa bảo đảm tốc độ 5× liên tục hay bộ nhớ dài hạn. Các bài trình duyệt có thời gian chạy chồng nhau.

Kiểm tra tính tương thích bằng đối tượng test và fixture, không khẳng định hiệu năng phân loại. Còn chờ dữ liệu, module DSP, schema, scaler, trọng số, split và kết quả của nhóm theo INTEGRATION.md. ICA không chạy trong pipeline thử nghiệm. Chưa thử trình duyệt Windows trực tiếp hoặc mọi tổ hợp tham số.

## Phụ lục · lần kiểm thử 25/12 và các tiêu chí kế thừa

Các số đo thời gian và 24 test trong phụ lục thuộc lần đầu. Ảnh D và log smoke được làm mới mỗi lần chạy, ảnh cũ đã sao lưu trong evidence/review/before/. Mốc nghiệm thu mới nhất nằm ở đầu báo cáo.

### Môi trường và bằng chứng

WSL2 Linux x86_64, AMD Ryzen 5 6600HS Creator Edition, CPU, Python 3.13.18 trong .venv. Streamlit 1.57.0, MNE 1.13.2, SciPy 1.18.1, NumPy 2.5.5, Plotly 7.3.0, Playwright 1.66.1. Xem [bản khóa](../requirements.lock). Không có notebook, dataset, checkpoint, mã trích đặc trưng hay kết quả nghiên cứu khi bắt đầu. Không huấn luyện và không tải dataset.

- `python -m pytest -v -rs` → [chi tiết và mã thoát](../evidence/final.txt). Hồi quy `python -m pytest -q -rs` → [kết quả](../evidence/pytest.txt). Các log A, B, C phản ánh từng mốc cũ.
- `python -m streamlit run scripts/app.py` và `python scripts/browser.py` tại gốc → [log máy chủ](../evidence/live.log), [Chromium](../evidence/live-browser.txt). Windows curl.exe truy cập localhost:8501/_stcore/health → [ok HTTP 200](../evidence/windows.txt). Chromium chạy trong WSL, chưa thao tác trên giao diện trình duyệt Windows.
- `bash scripts/smoke.sh check_c` và `bash scripts/smoke.sh check_d` → [C](../evidence/check_c.log), [D](../evidence/check_d.log), [log máy chủ D](../evidence/check_d-server.log). D chạy từ bản sao sạch tại đường dẫn có khoảng trắng, dùng .venv của repo. Mã thoát 0. Chặn yêu cầu HTTP ngoài loopback ở Chromium. Chưa ngắt kết nối mạng của toàn máy.
- Các fixture .set, vector, split, đối tượng giả đều là dữ liệu kiểm thử. Không dùng làm kết quả nghiên cứu trong ứng dụng.

## Đối chiếu tiêu chí

Mỗi mã dưới đây liên kết với test cùng tên trong [A](../tests/test_a.py), [B](../tests/test_b.py), [C](../tests/test_c.py) hoặc [kịch bản D](../scripts/check_d.py). PASS áp dụng cho phạm vi ghi trong bảng. SKIP trong bảng chỉ phần thiếu, không cộng thêm vào số test pytest.

| Mã | Điều kiện và kỳ vọng | Quan sát | Trạng thái |
|---|---|---|---|
| A1 | Mở không có Data và model | Seed 42, hướng dẫn cấu hình, AI khóa | PASS |
| A2 | Đối chiếu EEG thật với MNE | Thiếu .set thật. Đã đối chiếu riêng tệp tạo bằng SciPy với MNE ở A6 | SKIP |
| A3 | Rỗng, hỏng, thiếu .fdt, đường dẫn ngoài | Từ chối, báo lỗi gọn, không còn sóng cũ. Nạp lại tệp tốt cùng tên thành công | PASS |
| A4 | Trùng, phẳng, thiếu kênh, NaN, thiếu montage | Từ chối dữ liệu sai, báo kênh phẳng, bản đồ không khả dụng khi thiếu vị trí | PASS |
| A5 | Hai phiên, đổi seed, Raw và derivatives tổng hợp trùng tên | Không dùng lại khóa cache, nhãn hay kết quả cũ | PASS |
| A6 | Sin 20 µV, .set nhúng và .fdt rời, MNE trên 19 kênh | Đỉnh 20 µV, tên kênh và mảng sau chuyển từ V trùng khớp. Zoom thủ công chưa đo riêng | PASS |
| B1–B2 | Sin 10 + 50 Hz, Q 30, bỏ 2 s hai đầu | Suy hao 50 Hz 145,49 dB, thay đổi 10 Hz 0,00045 dB. Độ trễ ≤ 1 mẫu và sai số biên độ so với đáp ứng bình phương < 0,0001. [Log](../evidence/B.txt) | PASS |
| B3 | Q bằng 0, cắt đảo, chạm/vượt Nyquist, quá ngắn | Chặn 5 trường hợp | PASS |
| B4 | Gaussian, đổi seed, CAR, lấy mẫu lại | Tái lập, không sửa gốc, trung bình kênh < 1e-10 µV, 15.000 mẫu | PASS |
| B5 | Sin 6 và 10 Hz, đoạn phẳng, chuyển tần ở 30 s | Đỉnh đúng bin, băng trội đúng, tổng sai dưới 1 điểm %, tỷ số phẳng không xác định, STFT đổi đỉnh | PASS |
| B6 | 60 s và dưới 4 s, xung ở khung giữa | 29 khung, cuối 56–60 s, khung loại giữ mốc, đoạn ngắn không sinh epoch | PASS |
| B7 | Bước, phát/dừng, mũi tên, nhập thời điểm, 5× | Dừng không trượt, tua chính xác và tự dừng cuối ở cả hai lượt. Chưa kiểm điểm AI thật | PASS |
| B8 | Mẫu B ngắn hơn, biên độ gấp đôi | Giới hạn 15 s, công suất gấp bốn. [A/B](../evidence/B-maps.png) dùng cùng thang | PASS |
| B9 | Không lọc kép | Config tắt giữ nguyên fixture. Không có cặp Raw/derivatives thật. ICA chưa hỗ trợ | SKIP phần thật và ICA |
| C1–C2 | Thiếu checkpoint, sai lớp/kênh/scaler, trùng tập hoặc thiếu fold | Từ chối các cấu hình thử. Chưa đối chiếu checkpoint thật bị hỏng | PASS logic |
| C3 | Hai vector đổi thứ tự và một epoch loại | Trung bình AD 0,60, FTD 0,25, CN 0,15. Không dự đoán khi loại hết | PASS |
| C4 | So checkpoint và mã nhóm, sai số ≤ 1e-5 | Thiếu model và reference.json | SKIP |
| C5 | Đổi bộ lọc thử nghiệm, đảo kênh, thêm nhiễu | Tensor vào adapter giả giống nhau, chặn mô phỏng | PASS logic |
| C6 | Phiên ẩn, xem kết quả rồi mở nhãn và thoát | AppTest kiểm tra ẩn ID, khóa tệp/trang, mở nhãn có điều kiện, xóa kết quả. Chromium chỉ xác nhận khóa khi thiếu tài nguyên | PASS trên fixture |
| C7 | Trùng ID, thiếu lớp, ghép split, tính chỉ số riêng | Chặn trùng, bỏ chỉ số không đủ lớp. Ma trận tổng 3, Macro-F1 5/9, Balanced Accuracy 2/3 trên fixture | PASS |
| C8 | Nhãn quyết định, hòa phiếu | Không sinh xác suất. Chưa thử bốn model thật hoặc mất một trong bốn | PASS logic, NOT RUN model thật |
| D1–D4 | Chạy sạch, UI, hai vòng, thiếu tài nguyên | Lượt seed 43 và 72 thành công, khôi phục upload, không có lỗi console hoặc traceback trong log D cuối | PASS demo DSP |

## UI/UX

| Kích thước | Tổng quan | DSP | Phổ | AI | A/B | Đánh giá |
|---|---|---|---|---|---|---|
| 1366 × 768 | [1](../evidence/D-1366-1.png) | [2](../evidence/D-1366-2.png) | [3](../evidence/D-1366-3.png) | [4](../evidence/D-1366-4.png) | [5](../evidence/D-1366-5.png) | [6](../evidence/D-1366-6.png) |
| 1920 × 1080 | [1](../evidence/D-1920-1.png) | [2](../evidence/D-1920-2.png) | [3](../evidence/D-1920-3.png) | [4](../evidence/D-1920-4.png) | [5](../evidence/D-1920-5.png) | [6](../evidence/D-1920-6.png) |
| 900 × 820 | [1](../evidence/D-900-1.png) | [2](../evidence/D-900-2.png) | [3](../evidence/D-900-3.png) | [4](../evidence/D-900-4.png) | [5](../evidence/D-900-5.png) | [6](../evidence/D-900-6.png) |

PASS cho tải trang và chiều rộng vùng chính ở 18/18 trường hợp. Trong check_d.log mỗi cặp số là scrollWidth và clientWidth, chỉ số trang bắt đầu từ 0. Đã kiểm tra chữ Việt, đơn vị, màu, cách sắp xếp, cuộn tới [sáu bản đồ](../evidence/D-1366-3-maps.png) và [hai nhóm bản đồ](../evidence/D-1920-5-maps.png). Trên cửa sổ hẹp, một số nhãn dài vẫn xuống dòng và thang màu A/B nhỏ. Nên thu sidebar khi chiếu. Không kiểm từng tổ hợp phím, nút hoặc trạng thái tải model thật.

## Nhật ký sửa lỗi

| Phát hiện | Nguyên nhân và xử lý | Hồi quy |
|---|---|---|
| Plotly lỗi Series khi lần đầu thêm nhiễu | pandas chưa khởi tạo xong. Nạp trước khi vẽ | B_ui, [trước](../evidence/B-before.png), [sau khi thêm nhiễu](../evidence/B-after.png) |
| Topomap HTTP 500 trong khi phát | Đường phục vụ ảnh của Streamlit trả lỗi ASGI. Chuyển sang PNG do Matplotlib tính theo khung, đưa trực tiếp vào trang | Kiểm naturalWidth và log D. Log cũ server8502.log lưu lỗi |
| Nhãn bị tách ở 900 px | Thu gọn khoảng cách và giữ cụm ký tự cùng nhau | [Trước](../evidence/before-narrow.png), [sau](../evidence/D-900-5.png) |
| End không tua đến cuối trong Chromium | Không dựa vào End. Bổ sung ô Tua và đồng bộ callback với thanh trượt, dùng ArrowRight và Enter | B7_seek và hai lượt D. Không khẳng định End được hỗ trợ |
| Nạp lại trùng tên sau lỗi không phục hồi | Danh sách upload cũ còn trong widget. Tạo khóa mới theo lần nạp | [Tệp lỗi](../evidence/D-invalid.png), [nạp lại](../evidence/D-reloaded.png) |

## Hiệu năng và giới hạn lần đầu

[Benchmark](../evidence/benchmark.txt) dùng `python scripts/benchmark.py` cho fixture 19 × 30.000. Đọc .set từ bộ nhớ qua thư mục tạm 34,39 rồi 23,28 ms. DSP 84,24 ms, truy xuất lru_cache trong benchmark 0,019 ms. Welch và tích phân một khung 3,53 rồi 1,20 ms. STFT một kênh 0,73 rồi 0,59 ms. Các số này loại trừ vẽ giao diện. Trình duyệt mở lạnh khoảng 5,12 s gồm thời gian đợi kiểm thử. Bấm thêm nhiễu đến khi thấy chỉ số khoảng 0,79 và 0,81 s, có khoảng chờ cố định. RSS máy chủ 248 MiB ở trang đầu, 330 và 320 MiB sau hai lượt, 332 MiB sau nạp lại. Hai lượt chưa đủ kết luận về bộ nhớ dài hạn hay tốc độ phát thực tế trên bản ghi dài. Chưa đo suy luận.

Task 1 và 2 chạy được bằng fixture, còn thiếu dữ liệu thật. Task 3 có hợp đồng và giao diện, chưa xác minh pipeline train, fold hay hiệu năng mô hình. Task 4 hoàn tất kiểm thử khả thi cho demo DSP. Chưa có điều kiện nghiệm thu demo trọn vẹn. ICA, thống kê nhóm và đánh giá gộp cấp epoch ngoài dữ liệu timeline không có trong bản này.
