# NeuroScope
Gốc /home/tung625/projects/eeg · WSL2 · .venv Python 3.13.18
Chạy từ gốc với source .venv/bin/activate rồi python -m streamlit run scripts/app.py
Chỉ tìm thấy tài liệu và giao_dien_tham_khao.jpg cạnh file này. Không có AGENTS.md, notebook, code, Data, checkpoint, split hoặc kết quả.
1 DOING · 2 TODO · 3 TODO · 4 TODO
1 PARTIAL · evidence/A.txt, A.png · 3 PASS, A2 SKIP thiếu Data/sub-*/eeg/*.set. Chromium đổi seed và chuyển 6 mục thành công.
2 DOING · 3 TODO · 4 TODO · Streamlit 1.57, SciPy 1.18.1, MNE 1.13.2
2 PARTIAL · 14 PASS, 1 SKIP · evidence/regression.txt, B-*.png, browserB.txt. Đã chạy lọc, nhiễu, reset, bước, phát/dừng, so sánh. Chưa xác minh Raw/derivatives thật. ICA chưa hỗ trợ. Lỗi pandas và ảnh media đã sửa.
3 DOING · 4 TODO
3 PARTIAL · 20 PASS, A2 SKIP · evidence/C.txt, C3.png, C5.png, check_c.log. Chỉ có adapter và kiểm thử hợp đồng. Thiếu models/*.manifest.json, checkpoint, project_features.py, models/{splits.json,oof.csv}, mã tham chiếu. C4 NOT RUN.
4 DOING · kiểm tra Chromium 3 kích thước, hồi quy, tài liệu.

## Kết quả bàn giao
1 PARTIAL · nạp fixture nhúng/rời, đối chiếu MNE tổng hợp, A2 cần file thật.
2 PARTIAL · demo DSP, playback và A/B đã kiểm trên trình duyệt. Chưa có dữ liệu thật. Không chạy ICA.
3 PARTIAL · GUI và hợp đồng, C4 SKIP thiếu tài nguyên.
4 PASS cho demo DSP · 24 passed, 2 skipped, 0 failed. evidence/final.txt, check_d.log, D-*.png, windows.txt. Xem docs/TEST_REPORT.md để biết phạm vi.
Mở http://localhost:8501 từ Windows. Khởi động lại từ gốc bằng source .venv/bin/activate rồi python -m streamlit run scripts/app.py.
Tiếp tục khi có EEG_DATA hoặc Data/sub-*/eeg/*.set, .fdt tương ứng, participants.tsv/json, models/*.manifest.json, checkpoint, project_features.py cho baseline, models/oof.csv, splits.json và reference.json theo README. Chạy python -m pytest -v -rs và đối chiếu C4 trước khi trình diễn AI thật.

## Đợt rà soát lần hai
1 PASS trên fixture · 40 PASS, 2 SKIP. BACKEND_VALIDATION.md và evidence/review/. Chromium check_b thành công.
2 DOING · 3 TODO · 4 TODO.
2 PASS trên dữ liệu mô phỏng · Chromium 6 trang, sửa sidebar, kiểm tra đổi bước và đổi bản ghi. evidence/review/task2*.txt, home.png, ui*.png.
3 DOING · 4 TODO.
3 PARTIAL · 6 test tích hợp trên fixture, Preview 3 độ phân giải, bridge.py và INTEGRATION.md. Chờ DSP và checkpoint thật.
4 DOING · hồi quy toàn hệ thống ngày 26/12.
4 PASS cho phạm vi DSP thử nghiệm và AI Preview · 26/12/2026. 51 PASS, 2 SKIP (A2 và C4), exit 0. So số thật hiển thị với backend trên fixture, thử tệp lỗi và khôi phục, 2 vòng demo, 6 trang × 3 độ phân giải. Xem evidence/review/final.txt, evidence/check_{d,files,science,preview}.log và TEST_REPORT.md.
Bản đang chạy tại http://localhost:8501. Đã kiểm Chromium và Windows curl HTTP 200. Xem evidence/review/{live.log,windows.txt,live-browser.txt}.
Còn chờ module team_bridge, project_features, EEG thật, checkpoint, scaler, split và kết quả tham chiếu theo INTEGRATION.md. Khi có đủ, khởi động lại từ gốc rồi chạy python -m pytest -v -rs. Không công bố kết quả AI từ Preview.

## 26/12/2026 · Tích hợp repo nhóm sau khi nhận tài nguyên

- Đã nối DSP, 275 đặc trưng, HyperBrainNet ba lớp và AD/CN, ba baseline fold 0, bảng dự đoán ngoài mẫu và Blind Demo. Giữ riêng AI Preview.
- Kiểm thử với Raw và Derivatives của riêng sub-010, không tải toàn bộ dataset. 59 đạt, 1 bỏ qua cho manifest cũ. Chromium kiểm tra 3 kích thước và curl.exe Windows trả HTTP 200 trên cổng 8501.
- Xem [báo cáo](../TEST_REPORT.md) và [cách tích hợp](../INTEGRATION.md). Còn thiếu trọng số các seed còn lại, baseline fold 1–4 và tham chiếu chưa làm tròn để tái tạo toàn bộ đánh giá từ EEG.

## 27/12/2026 · Đồng bộ origin/main 149aacf

- Hợp nhất 5 commit mới với 3 commit cục bộ. Giữ cấu trúc notebooks, docs, scripts và src. Đã cập nhật báo cáo, sơ đồ, checkpoint, dữ liệu kết quả và hướng dẫn.
- NeuroScope dùng src/inference.py cho cả 10 checkpoint đa seed. Đã đối chiếu các mô hình ba lớp trên sub-010. Có điểm riêng từng nhánh, đối chứng Raw DSP và Derivatives, 5×5 CV, LOSO và các bảng nhị phân.
- 66 test đạt, 1 bỏ qua và 2 loại vì có huấn luyện. Đã thử Chromium ở ba kích thước và Windows trên localhost:8501. Xem [bằng chứng và giới hạn](../TEST_REPORT.md). Chưa có checkpoint Raw, baseline fold 1–4 và kết quả E1–E3.
