# Tích hợp phần 1–4 với NeuroScope

Ứng dụng chạy trong một tiến trình Streamlit. Thành viên phần 1–4 có thể giữ cấu trúc code của mình và thêm hàm chuyển đổi mỏng trong `scripts/`. Chỉ cài mã và checkpoint đã xác minh nguồn. Joblib và mã Python cục bộ có quyền của tiến trình.

## Pipeline đang dùng

[NeuroScope](../scripts/research.py) dùng mã và trọng số của nhóm ở `149aacf`. [Notebook 02](../notebooks/02_DSP_Preprocessing.ipynb) xử lý Raw. [Notebook 04](../notebooks/04_ML_DL_and_Statistics.ipynb) dùng [epoch_cache](../src/epoch_cache.py) để tạo cache từ Derivatives. App xử lý riêng bản ghi đang mở và gọi lại [mã DSP](../src/dsp_pipeline.py), [275 đặc trưng](../src/features.py) và hàm tạo tensor đa tỷ lệ của nhóm. [Adapter](../scripts/team_adapter.py) tạo tệp epoch float16 tạm để hàm nhóm đọc và dọn tệp sau khi trích đặc trưng.

| Luồng | Xử lý |
|---|---|
| Raw và mô phỏng → DSP nhóm | Notch 50 Hz Q=30, Butterworth 0,5–45 Hz bậc 4, CAR, tùy chọn FastICA, 250 Hz. ICA dùng Fp1/Fp2 ở 1–10 Hz, tối đa 2 thành phần có tương quan tuyệt đối ≥ 0,65. Nếu không hội tụ, ứng dụng cảnh báo. |
| Derivatives → AI | EEG nhắm mắt 500 Hz, µV, 19 kênh theo `STD_CHANNELS`. Giữ tín hiệu đã xử lý, chỉ lấy mẫu lại polyphase 250 Hz. Mỗi khung 4 giây, bước 2 giây, kích thước 19 × 1000. Đỉnh–đỉnh lớn nhất trong 1–300 µV. Nếu số khung đạt ít hơn max(10, ⌊0,25N⌋), mã nhóm lấy max(10, ⌊0,75N⌋) khung có biên độ thấp nhất, tối đa N khung. Giữ lại mốc thật trên timeline. |
| LR, SVM, RF | Đặc trưng float32 theo từng epoch. Dùng nguyên pipeline LR và SVM với scaler, RF dùng trực tiếp 275 cột. Kiểm tra lớp 0, 1, 2 tương ứng AD, FTD, CN. Lấy trung bình predict_proba trên epoch được giữ. |
| HyperBrainNet | [Trích đặc trưng đa tỷ lệ](../src/multiscale_features.py) trong bộ nhớ, làm tròn epoch về float16 như cache. Dùng [hai nhánh](../src/hyperbrainnet.py), scaler và trọng số lưu sẵn. Nhánh I ghép toàn bản ghi và trung bình 9 đoạn tỷ lệ 50/50. Nhánh II dùng hai trục Dem/CN và AD/FTD cho ba lớp hoặc một trục AD/CN. Hai nhánh đóng góp bằng nhau. Chỉ có điểm cấp người. |
| Kết quả lưu sẵn | Đọc `results/subject_predictions_3class.csv`, lấy CN bằng 1 − P_Dem. Mỗi cột đã làm tròn 4 chữ số. Dashboard tính lại các chỉ số trên 88 người. E5 chỉ nguồn Derivatives. Đối chứng Raw đầy đủ tương ứng E4. Chưa có kết quả E1–E3. |

**Fold và giới hạn.** Dựng lại StratifiedGroupKFold(5) từ 33.258 dòng `epochs_metadata.csv` bằng scikit-learn 1.8.0, theo thứ tự notebook 04. Kiểm tra không trùng ID giữa train và test, đối chiếu accuracy từng fold với 15 dòng log baseline. Tên tệp đánh số 0–4, log đánh số 1–5. AD/CN chia riêng trên 65 người. Chỉ dùng checkpoint đúng fold kiểm tra cho người có ID, đối chiếu số epoch trước suy luận. Tệp tải lên không có ID dùng fold 0 để thử, không được xem là ngoài mẫu. ID, nhãn và MMSE không đi vào đặc trưng. Chỉ đặt đúng bản ghi của ds004504 tại đường dẫn BIDS, vì ID và số epoch không xác thực được nội dung EEG.

**Checkpoint.** [Mã suy luận của nhóm](../src/inference.py) đọc đủ 3 seed của nhánh I và 5 seed cho mỗi trục của nhánh II. Có 5 fold cho mỗi bài toán HyperBrainNet. Tệp `baselines_3class_fold0.joblib` chỉ có LR, SVM và RF của fold 0. Không dùng checkpoint Derivatives để phân loại Raw. Bảng đối chứng Raw là kết quả tổng hợp, chưa có trọng số cho Raw.

**Nguồn số liệu trong Đánh giá.** App chỉ đọc kết quả nghiên cứu đã công bố trong repo.

- Ngoài mẫu tính lại từ CSV theo người. Với sub-010, cả bốn mô hình ba lớp khớp điểm đã làm tròn đến bốn chữ số thập phân. Xem [giới hạn kiểm chứng](TEST_REPORT.md).
- Thí nghiệm DSP đọc [đối chứng riêng](../results/dsp_raw_vs_derivatives_benchmark.json) của Raw sau Notch, Butterworth, CAR và FastICA với Derivatives. Chỉ so cặp trong cùng lần chạy. AUC ba lớp của HyperBrainNet trên Derivatives trong đối chứng là 0,8651, trong CSV ngoài mẫu là 0,8646.
- 5×5 CV và LOSO đọc [bảng đa giao thức](../results/multiprotocol_audit.json). LOSO-88 chỉ có hai nhánh và mô hình kết hợp. Nhị phân đọc [tổng hợp theo bài toán](../results/model_comparison_binary.csv).

Các checkpoint, CSV và JSON dùng trong app được đối chiếu [SHA-256](../scripts/research.sha256) trước khi nạp. PyTorch chạy trên CPU ở chế độ suy luận. Không đưa joblib hoặc checkpoint tải lên vào thư mục model.

## Adapter manifest tùy chọn

Phần dưới chỉ dành cho mô hình bổ sung theo giao diện cũ. Bốn mô hình của nhóm hoạt động qua `research.py` độc lập với manifest.

## EEG và DSP

Nạp tín hiệu liên tục theo [hướng dẫn NeuroScope](NEUROSCOPE.md). Nội bộ float64 [kênh,mẫu] µV. Nếu code nhóm dùng V, chia 10⁶ khi vào và nhân lại đúng một lần khi ra. File được gán µV theo quy ước EEGLAB nếu không có trường đơn vị. Không đổi tên kênh ngầm. Danh sách sau chỉ là thứ tự fixture, manifest phải lấy từ code huấn luyện.

```text
Fp1 Fp2 F7 F3 Fz F4 F8 T3 C3 Cz C4 T4 T5 P3 Pz P4 T6 O1 O2
```

Có hai đường xử lý. `sos-car-poly-v1` là DSP thí nghiệm hiện tại. Chỉ dùng cho model khi nhóm xác nhận khớp hoàn toàn. Với `team-v1`, bridge.py gọi hàm dưới đây thay toàn bộ chuỗi lọc, CAR và lấy mẫu lại. Hàm có thể gọi trực tiếp thư viện hoặc notebook đã tách thành module của nhóm.

```python
def preprocess(x, fs, channels, params):
    # x là bản sao µV theo thứ tự manifest. params lấy từ dsp.params.
    y, fs_out = run_team_pipeline(x, fs, channels, **params)
    return dict(data=y, fs=fs_out, channels=channels, unit="uV", start_s=0)
```

Trả về mảng thực dấu phẩy động, hữu hạn, đúng thứ tự, giữ gốc thời gian và số mẫu ceil(N × 250/fs). UI phục hồi thứ tự hiển thị ban đầu. Không cắt bỏ epoch trong preprocess. Ứng dụng giữ khung 4 s, bước 2 s, loại nếu đỉnh–đỉnh vượt limit trên bất kỳ kênh nào. Với dữ liệu đã cắt, mask artifact riêng, bước khác hoặc kiểu chuẩn hóa khác, cần ánh xạ thêm tại bridge và ai.infer trước khi chạy. Không gắn mốc giả. Lỗi contract phát sinh Problem, lỗi thư viện được báo riêng theo model. Chọn **Dùng cấu hình AI** để xem tín hiệu theo đúng pipeline, **Đặt lại** để trở về thử nghiệm.

## Manifest và model

Ví dụ cấu trúc dưới đây chỉ mô tả định dạng, không phải fold hay kết quả thật. Thay toàn bộ giá trị minh họa bằng thông tin nhóm xác nhận. Đặt checkpoint tương đối với models/.

```json
{
  "name":"EEGNet", "architecture":"tên-kiến-trúc", "version":"phiên-bản",
  "format":"torchscript", "checkpoint":"fold-1/network.pt", "fold":"1",
  "source":"Raw", "fs":500, "unit":"uV",
  "channels":["Fp1","Fp2","F7","F3","Fz","F4","F8","T3","C3","Cz","C4","T4","T5","P3","Pz","P4","T6","O1","O2"],
  "pipeline":"team-v1", "dsp":{"params":{},"rate":250,"limit":150},
  "shape":[19,1000], "stride":500, "normalize":"none",
  "classes":["AD","FTD","CN"], "output":"logits", "aggregation":"mean",
  "train":["sub-TRAIN"], "validation":["sub-VAL"], "test":["sub-TEST"],
  "external":false
}
```

- Với DSP thử nghiệm, thay pipeline và toàn bộ dsp bằng các trường trong [hướng dẫn NeuroScope](NEUROSCOPE.md). Không thêm nhiễu vào luồng AI. Chọn Raw hoặc Derivatives đúng nguồn. Không áp dụng hai pipeline liên tiếp.
- EEGNet nhận [B,1,19,1000] float32, B ≤ 32. Dùng torchscript hoặc state_dict. Với state_dict cung cấp thêm `team_bridge.build_eegnet(architecture)` trả nn.Module khớp khóa và shape. Cài đúng torch CPU trong .venv. Dùng weights_only và strict, eval và inference_mode. Trả [B,3]. Chỉ áp dụng softmax cho logits.
- LR, SVM, RF dùng `project_features.extract(batch,250)`, đầu vào [B,19,1000] float32, trả DataFrame [B,K] đúng thứ tự từng epoch. Manifest cần features là danh sách K tên duy nhất, scaler bằng pipeline cho bước scaler trong joblib hoặc separate kèm scaler_file tương đối. Không fit lại scaler. Model cần classes_ đúng thứ tự manifest. Không tự suy 190 cột.
- normalize nhận none hoặc channel_z_epoch. Dùng probabilities và mean cho xác suất hợp lệ. Với SVM không có xác suất dùng decision và majority theo nhãn predict, hòa phiếu không kết luận. Không bỏ vị trí None của epoch loại. Không dùng ID, MMSE hoặc nhãn làm đặc trưng.
- Chỉ cho upload nếu manifest khai báo external bằng true. Không coi upload là ngoài mẫu. Blind Demo yêu cầu đúng split hoặc OOF, không nhận Preview.

## Kết quả ngoài mẫu

Xuất UTF-8, JSON là mảng các object có cùng khóa như tiêu đề CSV. Nếu có cả hai file thì dùng CSV. Một dòng mỗi người/model/cấu hình, giữ tiền tố sub- và số 0. Không bỏ trống trường bắt buộc.

```text
id,model,experiment,version,condition,fold,source,true,pred,AD,FTD,CN
```

Ba cột cuối có thể bỏ đồng thời. Nếu có, điểm hữu hạn trong [0,1], tổng bằng 1. `splits.json` là mảng object có model,experiment,version,condition,fold,train,validation,test. Không có hai khai báo cùng khóa. Mỗi người phải ở test và vắng trong hai tập còn lại. version và condition phải phân biệt dữ liệu và điều kiện huấn luyện. Không so Δ khi khác tập người hoặc fold. Dashboard tính thống kê từ dòng đã xuất, không train hoặc chạy lại cross-validation. AUC OvR chỉ hiện khi đủ lớp và điểm.

## Nghiệm thu

Khởi động lại sau khi thêm tài nguyên. Chạy `python -m pytest -v -rs -k 'not reproduces_the_seed_ensemble'`. Với reference.json là mảng object chứa name,version,fold,id,label,rows, mỗi phần tử rows là null, nhãn quyết định hoặc vector AD/FTD/CN. Đối chiếu bằng `python -m pytest -v -k "A2 or C4"`, yêu cầu cùng epoch, cùng nhãn, sai số tuyệt đối ≤ 1e-5. Chỉ dùng bản ghi duy nhất cho từng người/nguồn khi chạy C4. Nếu khác, kiểm tra thứ tự kênh, chuẩn hóa và đơn vị trước khi xem mô hình. Không báo PASS bằng dữ liệu Preview.
