# NeuroScope

Ứng dụng Streamlit chạy trên CPU, dùng để trình bày xử lý tín hiệu EEG. Bản demo chạy với tín hiệu mô phỏng 19 kênh. Để chạy checkpoint của nhóm, chọn Derivatives và tắt AI Preview. Không sử dụng cho chẩn đoán.

## Bản tích hợp ngày 27/12/2026

HyperBrainNet dùng đầy đủ các seed của nhóm từ `149aacf`. Xem điểm từng nhánh sau khi chạy phân loại. Trang **Đánh giá** có kết quả ngoài mẫu, đối chứng Raw DSP và Derivatives, 5×5 CV, LOSO-88 và hai bảng nhị phân. Các bảng đã tính sẵn mở được khi chưa có EEG trên máy. Xem [ảnh lần tích hợp này](../evidence/149aacf/).

- **Xem thử AI** tại Phân loại AI → AI Preview. Chọn model, bấm điểm trên timeline hoặc kéo thanh epoch. Đến Đánh giá để xem ma trận, ROC và bảng so sánh. Tắt AI Preview để quay về dữ liệu thực. Preview không đọc EEG đang mở, không chạy checkpoint và không khả dụng ở Blind Demo.
- **Phát lại** dùng chung mốc cho sóng, PSD, vùng STFT và sáu bản đồ. Chọn bước 1/2/4/8 giây, tốc độ 0,5× đến 5× hoặc nhập giây vào ô Tua. Khung phân tích dài tối đa 4 giây. Điểm AI chỉ hiện nếu trùng cấu hình và mốc bắt đầu epoch 2 giây. Có thể tua đến mốc lẻ mà không nhận điểm epoch khác.
- **Tích hợp** theo [INTEGRATION.md](INTEGRATION.md) và [bảng kiểm chứng backend](BACKEND_VALIDATION.md). Các module spectral.py và topography.py xử lý số liệu độc lập với Streamlit. research.py nối pipeline nhóm. bridge.py dành cho manifest bổ sung.
- **Kiểm thử** xem [báo cáo mới](TEST_REPORT.md) và [ảnh trước/sau](../evidence/review/). Xem [ảnh tích hợp](../evidence/group/) và [test trên EEG thật](../tests/test_research.py).

## Chạy nhanh

Cần [Python 3.13](https://www.python.org/downloads/) (tối thiểu 3.12) và Internet cho lần đầu. Từ gốc repo hoặc thư mục giải nén gói demo:

| Hệ điều hành | Cách mở |
|---|---|
| Windows | Bấm đúp `NeuroScope.bat` |
| Linux, macOS, WSL | `bash neuroscope.sh` |

Lần đầu, chương trình cài thư viện theo `requirements.lock` vào `.venv-app` rồi mở trình duyệt. Thư viện chiếm khoảng 2 GB. Các lần sau mở ngay, không cần mạng. Nếu cổng 8501 bận, chương trình chọn cổng trống kế tiếp và in địa chỉ. Khi mạng trên Linux chặn download.pytorch.org, thêm `--pypi-torch` (tải thêm vài GB CUDA). Trên Windows và macOS (chip Apple), PyTorch CPU luôn lấy từ PyPI.

### Docker

```bash
docker compose up --build
```

Mở [localhost:8501](http://localhost:8501). Container chỉ mở cổng cho máy đang chạy và đọc `Data/` ở chế độ chỉ đọc. Image khoảng 3 GB và không chứa EEG.

### Tạo gói demo

```bash
python scripts/package.py            # dist/NeuroScope-demo.zip, khoảng 66 MB
python scripts/package.py --sample   # kèm EEG công khai sub-010, khoảng 147 MB
```

Gói gồm mã app, checkpoint và kết quả đã đối chiếu SHA-256, không kèm Python hay thư viện. Lệnh dừng nếu checkpoint hoặc bảng kết quả khác `scripts/research.sha256`. Với `--sample`, cần có sub-010 trong `Data/` (xem [cách tải](#tích-hợp-ai)).

## Chạy từ WSL

Môi trường riêng `.venv` đã được tạo tại gốc repo. Mở terminal tại thư mục gốc của repo rồi khởi động để Streamlit đọc theme và chỉ lắng nghe loopback.

```bash
source .venv/bin/activate
python -m streamlit run scripts/app.py
```

Trên Windows mở [localhost:8501](http://localhost:8501). Giữ WSL và tiến trình Streamlit chạy. Nếu cổng bận, thêm `--server.port 8505` rồi mở cổng đó. Khởi động lại khi đổi code, môi trường hoặc tài nguyên. Không cần Internet trong lúc demo.

Để cài lại trong bản sao sạch, dùng Python 3.13 và uv. Bản khóa đã kiểm thử trên WSL x86_64.

```bash
uv venv --python 3.13 .venv
uv pip install -r requirements.lock
source .venv/bin/activate
python -m pytest -q -rs -k 'not reproduces_the_seed_ensemble'
```

`requirements-app.txt` liệt kê phụ thuộc ứng dụng. `requirements.txt` ở gốc dành cho notebook và pipeline nghiên cứu của nhóm. Bản khóa có torch 2.10.0+cpu và scikit-learn 1.8.0 đã kiểm thử với các checkpoint mới. Hai test bị loại bởi bộ lọc trên có huấn luyện trên dữ liệu tổng hợp. Không tải model trong giao diện.

## Dữ liệu

Ví dụ, đặt `export DSP_DATA_DIR="/mnt/d/EEG Data/ds004504"` trước khi chạy. App ưu tiên `DSP_DATA_DIR`, sau đó `EEG_DATA`, mặc định là `Data/`.

| Thành phần | Vị trí và cách đọc |
|---|---|
| Raw | `sub-001/eeg/sub-001_task-eyesclosed_eeg.set` bên dưới thư mục dữ liệu |
| Derivatives | `derivatives/sub-001/eeg/sub-001_task-eyesclosed_eeg.set`, cũng tìm đệ quy dưới derivatives |
| Người tham gia | `participants.tsv` với participant_id, Group và MMSE tùy chọn. Chỉ dùng A/F/C khi `participants.json` có Group.Levels mô tả Alzheimer, frontotemporal và control hoặc Healthy Group tương ứng |
| Upload .set | Chọn đồng thời một .set và .fdt nếu có. Tham chiếu phải là tên tệp cùng thư mục. Thư mục tạm tự dọn sau mỗi lần đọc |
| Upload .edf | Một tệp EDF hoặc EDF+ liên tục, đơn vị µV, mV hoặc V. Nhãn như `EEG Fp1-REF` được đưa về tên 10–20, T7/T8/P7/P8 đổi thành T3/T4/T5/T6. Kênh không phải EEG và chuyển đạo lưỡng cực bị bỏ qua. Mọi thay đổi ghi ở **Chất lượng bản ghi**. Không nhận EDF+D hay BDF |
| Điều kiện để chạy AI | Derivatives, 500 Hz, đủ 19 kênh. Tệp tải lên còn nhiều năng lượng trên 45 Hz bị khóa vì giống Raw, dù được chọn là Derivatives |
| Đơn vị | EEG liên tục EEGLAB MAT v5, kênh × mẫu, µV. .fdt little-endian float32, mẫu × kênh. Không nhận MAT v7.3, dữ liệu đã chia trial hay đơn vị khác |
| Montage | Tên điện cực phải khớp chính xác bộ 10–20 colin27_1020 của MNE. Đây là vị trí chuẩn theo tên, không phải tọa độ đo riêng. Không tự đổi tên hoặc suy nhãn từ ID |

Dùng **Chọn bản ghi** trên Tổng quan để nạp. Với dữ liệu nhiều phiên, chọn đúng tệp. Blind Demo chỉ lấy người có một bản ghi thuộc nguồn tương ứng. Nên kiểm tra file và nhãn đã ghép đúng trước buổi demo. Mỗi phiên giữ riêng tín hiệu và tối đa hai kết quả DSP. Bản ghi mới có khóa riêng dù trùng tên. Không tải toàn bộ dataset.

## Bản đồ XAI

Sau **Chạy phân loại**, chọn HyperBrainNet ở **Xem chi tiết**. App dùng cùng phương pháp với hình 18 của báo cáo.

- **Topomap** là Gradient × Input trên ma trận kết nối 19 × 19 của nhánh I, trung bình 3 seed, mỗi bản đồ chia cho điện cực cao nhất. Hình 18 chỉ dùng seed đầu và lấy trung bình theo người, nên bản đồ của một người có thể khác.
- **Attention** của nhánh II cho biết trọng số từng nhóm đặc trưng, trung bình 5 seed.
- **Giới hạn.** Trên 88 người, tương quan giữa các seed có trung vị khoảng 0,6 và bản đồ của ba lớp gần trùng nhau (khoảng 0,96). Bản đồ mô tả mô hình, không chỉ ra vùng tổn thương và không dùng để phân biệt AD với FTD.

## Tích hợp AI

Ứng dụng tự đọc `models/` và `results/` của nhóm. Xem [cách xử lý tín hiệu, dữ liệu và giới hạn checkpoint](INTEGRATION.md). Nếu mới clone repo và chưa có Data, có thể tải riêng dữ liệu công khai mẫu từ bucket OpenNeuro bằng Bash tại gốc dự án. Lệnh bỏ qua tệp đã có.

```bash
for key in participants.json participants.tsv {derivatives/,}sub-010/eeg/sub-010_task-eyesclosed_eeg.set; do
    if [ ! -e "Data/$key" ]; then
        curl -fsSL --create-dirs "https://s3.amazonaws.com/openneuro.org/ds004504/$key" -o "Data/$key.part" && mv -n "Data/$key.part" "Data/$key"
    fi
done
```

Quét lại thư mục Dataset hoặc khởi động lại. Mở EEG thật ở Tổng quan. Trong Phân loại AI, chọn bài toán, model và Chạy phân loại. Dùng Xem kết quả đã tính trước để mở điểm từ CSV ba lớp. Xem đầu vào AI chuyển qua Phổ & Topomap đúng cấu hình. Với bản ghi Raw, có thể thử FastICA trong Xử lý DSP → DSP nhóm.

### Hợp đồng manifest tùy chọn

Dưới đây là hợp đồng chính. Các lựa chọn thay thế được ghi trong [INTEGRATION.md](INTEGRATION.md). Đây là hợp đồng adapter cục bộ, chưa được đối chiếu với code huấn luyện. Chỉ đặt artifact do nhóm kiểm soát trong `models/`. Joblib có thể thực thi mã khi đọc. Không đặt checkpoint nhận từ người dùng vào thư mục này.

| Tài nguyên | Hợp đồng |
|---|---|
| `models/<tên>.manifest.json` | Một JSON cho mỗi model và fold. Các trường bắt buộc mô tả dưới đây |
| EEGNet | `checkpoint` tương đối bên trong models, TorchScript hoặc state_dict qua team_bridge.build_eegnet, CPU nhận float32 [batch,1,19,1000], trả [batch,3]. Chạy eval và inference_mode |
| LR, SVM, RF | Pipeline joblib có bước scaler hoặc scaler tách riêng, classes_ bằng classes. Đặt đúng code trích đặc trưng của nhóm ở `project_features.py`. Hàm `extract(batch,250)` nhận [batch,19,1000], trả DataFrame có thứ tự cột bằng features |
| `models/oof.csv` | Hoặc models/oof.json dạng mảng object. CSV được ưu tiên nếu có cả hai. Bảng cấp người với id,model,experiment,version,condition,fold,source,true,pred và tùy chọn đủ ba cột AD,FTD,CN. Mỗi tổ hợp người/model/thí nghiệm/phiên bản/điều kiện chỉ có một dòng |
| `models/splits.json` | Danh sách JSON gồm model,experiment,version,condition,fold,train,validation,test cho từng cấu hình có kết quả. Các danh sách ID phải rời nhau. Dùng đúng ID BIDS phân biệt hoa thường, giữ tiền tố và số 0 |
| `models/reference.json` | Danh sách đối chiếu C4 gồm name,version,fold,id,label,rows. Mỗi dòng epoch trong rows là null khi loại, nhãn khi chỉ có quyết định hoặc vector theo AD, FTD, CN |

Manifest cần `name` thuộc EEGNet, LR, SVM, RF cùng `architecture`, `version`, `checkpoint`, `fold` dạng chuỗi không rỗng, `source` Raw hoặc Derivatives, `fs` gốc, `channels` là danh sách 19 tên đúng thứ tự train, `classes` là thứ tự ba nhãn, `train`, `validation`, `test` là danh sách ID. Chỉ đặt `external: true` nếu cho phép chạy trên upload chưa biết lịch sử train.

- Pipeline thử nghiệm dùng `pipeline=sos-car-poly-v1`. Pipeline chính thức có thể dùng `team-v1` với team_bridge.preprocess. Cả hai dùng `unit=uV`, `shape=[19,1000]`, `stride=500`, đích 250 Hz. `normalize` nhận none hoặc channel_z_epoch (z-score từng kênh trong từng epoch, ddof 0).
- Với DSP thử nghiệm, `dsp` chứa chính xác notch, q, low, high, order, car (boolean), rate, limit. Tần số theo Hz và limit theo µV. Dùng 0 để tắt notch, cả hai biên, lấy mẫu lại hoặc loại epoch. Thứ tự là SOS notch và Butterworth hai chiều trên toàn bản ghi, CAR, polyphase, cửa sổ 4 s bước 2 s, loại khi bất kỳ kênh nào vượt ngưỡng đỉnh–đỉnh rồi chuẩn hóa. Giữ mốc các khung bị loại. Thử nghiệm nhiễu độc lập với AI.
- `output` nhận probabilities hoặc logits (EEGNet), `aggregation=mean`. Với baseline cần thêm `features` và `scaler=pipeline`. Nếu chỉ dự đoán nhãn thì dùng decision và majority, hòa phiếu sẽ không kết luận. Không gộp điểm giữa các model.
- Với OOF, dùng condition để nhận diện cùng điều kiện huấn luyện, version để nhận diện cùng phiên bản dữ liệu/quy trình. Δ chỉ hiện khi cùng model, version, condition và tập cặp người–fold. Chọn cấu hình cụ thể trong Đánh giá. Khi có nhiều thí nghiệm, chọn theo phiên bản, điều kiện và thí nghiệm ở trang AI. Blind Demo ẩn lựa chọn và dùng nhóm đầu theo thứ tự sắp xếp.
- Nếu pipeline khác, điều chỉnh adapter trong ai.py và bổ sung test trước khi dùng. Không sửa trọng số hay tự điền tham số chưa biết. Chỉ công bố kết quả sau đối chiếu C4 và kiểm tra fold.

## Kiểm thử

Các ảnh và log cũ trong `evidence/` được lưu cục bộ. Khi chạy lại smoke test, ứng dụng tạo thư mục này để ghi bằng chứng mới.

```bash
source .venv/bin/activate
python -m pytest -q -rs -k 'not reproduces_the_seed_ensemble'
python scripts/benchmark.py
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv/browsers"
python -m playwright install chromium --only-shell
bash scripts/smoke.sh check_b
bash scripts/smoke.sh check_c
bash scripts/smoke.sh check_d
bash scripts/smoke.sh check_science
bash scripts/smoke.sh check_files
bash scripts/smoke.sh check_preview
bash scripts/smoke.sh check_group  # cần mẫu công khai sub-010
```

Lệnh cài Chromium cần mạng một lần nếu chưa có trình duyệt trong cache. Smoke test dùng cổng riêng 8504 và ghi lại evidence/. Dùng môi trường sạch không có dữ liệu định danh khi chụp ảnh. Với artifact thật chạy `python -m pytest -v -k "A2 or C4"`. Đọc [DEMO.md](DEMO.md), [TEST_REPORT.md](TEST_REPORT.md) và [tiến độ](specs/PROGRESS.md).
