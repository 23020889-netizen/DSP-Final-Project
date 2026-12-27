# Kiểm chứng backend NeuroScope

Các liên kết trong `evidence/` trỏ tới ảnh và log kiểm thử trên máy thực hiện. Các lệnh kiểm thử trong [hướng dẫn NeuroScope](NEUROSCOPE.md) tạo lại bằng chứng cho lần chạy mới.

## Tích hợp ds004504 ngày 27/12/2026

[Hàm suy luận](../src/inference.py) đọc trọng số đa seed cho AD/FTD/CN và AD/CN. [Bảng đối chứng](../scripts/audit_ui.py) đọc CSV và JSON qua kiểm tra SHA-256. [Kết quả và giới hạn](TEST_REPORT.md) ghi rõ các kiểm tra trên EEG thật và tensor tổng hợp.

[Adapter của nhóm](../scripts/research.py) và [bộ test](../tests/test_research.py) bổ sung cho đợt rà soát bên dưới. Xem [mức kiểm chứng thực tế](TEST_REPORT.md).

| Hàm | Đầu vào | Đầu ra và nơi dùng |
|---|---|---|
| pipeline, windows | 19 × N µV, 500 Hz, thứ tự theo tên kênh | EEG 250 Hz float32 và mask theo mốc 2 s cho DSP, phát lại và AI |
| inputs | Derivatives đủ kênh, đúng fs, số epoch đúng metadata nếu có ID | B × 19 × 1000 và B × 275 float32 cho model |
| extract_subject_features | Epoch và 275 đặc trưng cấp khung | 10 × 28 × 19 × 19, 10 × 427, 10 × 1267 và các nhánh cấp người |
| infer_group | Bản ghi, model, ánh xạ fold, bài toán | Điểm cấp người 3 hoặc 2 lớp, timeline chỉ có cho baseline |
| cohort | Metadata epoch, CSV dự đoán và log baseline | 352 dự đoán, số khung, fold cho 88 người và 65 người AD/CN |

## Đợt rà soát 25/12/2026

 Mọi phép đo bên dưới dùng tín hiệu tổng hợp. Pipeline hiện tại phục vụ thử nghiệm ứng dụng. Tại thời điểm này nhóm chưa bàn giao pipeline. PASS chỉ áp dụng cho phạm vi ở cột cuối. C là số kênh, N số mẫu, fs tính bằng Hz, M = ceil(N × fs đích / fs), F số bin, T số cửa sổ, B số epoch trong batch, K số cột đặc trưng.

| Chức năng · module.hàm | Đầu vào và điều kiện | Đầu ra, kiểu và đơn vị | Nơi dùng | Test và trạng thái |
|---|---|---|---|---|
| Tìm dữ liệu · records.datasets/metadata | Path BIDS, participant_id, Group.Levels | dict theo ID/nguồn, danh sách Path hoặc nhãn/MMSE | chọn người, mở nhãn | A5 PASS đường dẫn tổng hợp, metadata thật chờ |
| Mô phỏng · records.simulate | seed nguyên không âm | Record float64 [19,30000] µV 500 Hz | 6 trang | A1, B4 PASS |
| EEGLAB · records.read_set/upload | MAT v5 liên tục, đơn vị µV, .fdt đúng tên, float32 little-endian [N,C] | Record float64 [C,N] µV, fs và N/fs giây | tổng quan, DSP, AI | A3,A5,A6,test_set_contract PASS gồm MNE tổng hợp. A2 SKIP |
| Kiểm tra · Record.__post_init__ | ma trận thực hữu hạn, fs dương, tên duy nhất | danh sách thiếu/phẳng, biên độ µV, mảng chỉ đọc, khóa bản ghi | cảnh báo, khóa AI, cache | A4 PASS |
| Nhiễu · dsp.process | x [C,N], biên độ µV, seed, mốc xung s | z [C,N] µV. Sin, trôi và xung chung các kênh, Gaussian độc lập | DSP, RMSE | B4, noise_and_car PASS |
| Notch · dsp.filters/process | 0 < f < fs/2, Q dương hoặc tắt | SOS float [L,6], lọc hai chiều, µV [C,N] | Butterworth, đáp ứng | B1–3 PASS trên sin |
| Butterworth · dsp.filters/process | biên có thứ tự dưới Nyquist, bậc nguyên 1–10 | SOS, µV [C,N], không dịch mốc | CAR | bandpass_reference PASS đối chiếu công thức biến đổi song tuyến tại 1,3,10,40,80 Hz |
| CAR · dsp.process | ít nhất hai kênh | µV [C,N], trung bình kênh bằng 0 theo từng mẫu | resample | single_car, noise_and_car PASS. CAR cũng khử nhiễu đồng pha |
| ICA | chưa có bộ chọn thành phần | không chạy | chờ nhóm | NOT RUN |
| Lấy mẫu · dsp.resample | fs, đích hợp lệ, tỷ lệ hữu tỷ | float [C,M] µV sau polyphase, fs mới | phổ, epoch, AI | B4, decimation_and_threshold PASS gồm sin 190 Hz giảm 500→250 Hz |
| Chia và loại · dsp.epochs | [C,M], fs mới, ngưỡng µV | iterator (giây đầu, [C,4fs], bool). Bước 2 s, loại nếu có kênh vượt ngưỡng | AI, chi tiết DSP | B6 PASS, bằng ngưỡng vẫn giữ, 299 khung trên 600 s |
| Sóng · plots.wave/display_indices | [C,N], kênh, khoảng nửa mở [a,b) s | Plotly x s, y µV có offset, tooltip µV gốc | tổng quan, so sánh | bounds, A6 PASS. Chỉ giảm điểm khi vẽ |
| Welch · spectral.spectrum | 1D hoặc [C,N], ≥2 mẫu | f [F] Hz, P [...,F] µV²/Hz | PSD, công suất | B5, spectral_units PASS |
| Tích phân · spectral.integral/power | PSD tuyến tính, nội suy hai biên | float [5,C] µV² và %, [C] tỷ số. Không đủ phổ hoặc mẫu số nhỏ trả NaN | bảng, bản đồ, A/B | B5 PASS. Sin 20 µV tại 10 Hz cho 200 µV² |
| STFT · spectral.stft | kênh [N], Hann, 0 ≤ overlap < 1 | Hz [F], tâm cửa sổ s [T], [F,T] dB re 1 µV²/Hz | heatmap | B5, spectral_units PASS cả năng lượng và thời gian. Không có trang FFT riêng |
| Chỉ số · spectral.measurements/errors | cùng lưới, cùng đoạn | RMS, đỉnh–đỉnh, RMSE µV, 49–51 Hz µV², r, SNR dB | DSP | B_ui và đối chiếu giao diện |
| Điện cực · records.montage, topography.render | tên đúng colin27_1020, ≥4 điểm, [6,C] hoặc [3,C] | MNE Info theo đúng thứ tự, PNG dùng µV² hoặc tỷ số | phát lại, A/B | electrodes PASS đảo kênh, D kiểm ảnh. Không phải tọa độ cá nhân |
| So sánh · analysis_ui.compare, spectral.shared_limits | hai Record cùng nguồn, kênh chung, cùng cấu hình | đoạn ≤10 s, cùng thang sóng, từng cặp bản đồ, STFT | A/B | B8, bounds PASS |
| Cache · dsp.cached_process | token theo lần nạp × Config gồm seed × phiên bản | tuple z, y, fs, SOS, tối đa 2 bản trong session | DSP, phổ, A/B | A5, benchmark và D |
| Trích đặc trưng · project_features.extract | float32 [B,19,1000] sau chuẩn hóa đúng manifest | DataFrame [B,K] đúng tên và thứ tự | scaler và LR/SVM/RF | chờ code nhóm, kiểm giao diện bằng test |
| AI · ai.validate/adapter/infer | nguồn thật, checkpoint cục bộ, split hợp lệ, [B,1,19,1000] EEGNet hoặc [B,K] baseline | vector [B,3] AD,FTD,CN hoặc nhãn, None ở khung loại | tổng hợp, timeline | C1,C2,C5 PASS hợp đồng, C4 SKIP |
| Tổng hợp · ai.aggregate | danh sách vector hay nhãn cùng model | nhãn, điểm [3] hoặc None | AI, mở nhãn | C3,C8 PASS fixture |
| Đánh giá · ai.oof/metrics | bảng người có split, điểm tùy chọn | dict chỉ số, int [3,3], bảng lớp | Đánh giá | C7 PASS fixture, chưa có OOF thật |

## Kết quả và giới hạn

- [Baseline](../evidence/review/baseline.txt) 24 PASS, 2 SKIP. [Test mở rộng trước sửa](../evidence/review/reproduced.txt) có 12 lỗi gồm kiểm tra API chưa có. [Sau sửa](../evidence/review/task1.txt) 40 PASS, 2 SKIP.
- [Đo trên CPU](../evidence/review/perf.txt) bằng python scripts/benchmark.py. Đọc fixture 60 s mất 19,04 rồi 17,32 ms. DSP 55,18 rồi 0,042 ms khi cache trúng. Với 600 s, 515,93 rồi 0,021 ms. RSS tiến trình benchmark sau DSP 193,3 MiB, không phải đỉnh RAM. Tín hiệu dài ghép lặp để đo tải.
- Luồng nghiên cứu cần đối chiếu với nhóm bằng A2/C4. Không sử dụng kết quả Preview thay kiểm chứng. Xem INTEGRATION.md và TEST_REPORT.md.

## Hồi quy cuối 26/12/2026

[51 PASS, 2 SKIP](../evidence/review/final.txt). [So khớp Chromium](../evidence/check_science.log) xác minh mẫu sóng, suy hao, tỷ số, thời gian STFT và A/B. [Đọc tệp](../evidence/check_files.log) bao gồm .fdt rời trên dữ liệu tổng hợp. Hợp đồng mở rộng như sau.

| Chức năng | Đầu vào | Đầu ra và nơi sử dụng | Kiểm chứng |
|---|---|---|---|
| bridge.team_process | Record, TeamConfig, tham số JSON | tín hiệu µV float [C,M] đúng thứ tự, 250 Hz, mốc 0 cho app và epoch | test_team_input_and_bad_outputs PASS bằng hàm thử, chờ DSP thật |
| bridge.feature_table | tensor float32 [B,19,1000], schema K tên | DataFrame [B,K] hữu hạn cho bộ phân loại | test_baseline_batch PASS trên LR, RF, SVM thay thế chỉ trong test, batch 32/32/25 |
| ai.infer sau read_set | .set tổng hợp 19 kênh đảo thứ tự | 29 khung đúng thứ tự, một vector cấp người | test_real_loader_to_adapter PASS đối tượng thử, không phải C4 |
| ai.oof | CSV hoặc mảng JSON và splits.json | DataFrame chuẩn cho đánh giá và xem lại | test_json_csv_equivalence, test_oof_invalid_probabilities PASS |
| preview.examples và dashboard | Không nhận Record hoặc checkpoint | dict 4 model × 29 vị trí và bảng riêng 36 ví dụ/model, đơn vị điểm 0–1 | test_preview_isolation và check_preview PASS. Chỉ minh họa |
| Kiểm soát phiên | token bản ghi, cấu hình và phiên bản, cờ phát | tối đa 2 kết quả DSP, 4 ảnh, một STFT mỗi phiên. Xóa khi đổi bản | test_cache_eviction, test_player_controls PASS |
