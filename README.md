# DSP Final Project — Xử lý Tín hiệu Điện não đồ (EEG), Trực quan hóa Topomap và Phân loại Suy giảm Trí nhớ với `HyperBrainNet`

Đồ án môn học **Xử lý Tín hiệu Số (Digital Signal Processing — DSP)** xây dựng trọn vẹn chuỗi xử lý tín hiệu điện não đồ (EEG), phân tích phổ / thời gian–tần số / bản đồ địa hình não (Topomap) / kết nối chức năng, và phân loại suy giảm trí nhớ (**Alzheimer — AD**, **Sa sút trí tuệ trán–thái dương — FTD**, **Đối chứng khỏe mạnh — CN**) trên tập dữ liệu lâm sàng **OpenNeuro `ds004504`** (88 đối tượng, 19 kênh chuẩn 10–20, $f_s = 500\text{ Hz}$).

![HyperBrainNet Architecture](figures/fig_model_hyperbrainnet_diagram.png)

---

## 1. Cấu trúc dự án

```text
DSP-Final-Project/
├── notebooks/           # Notebook phân tích dữ liệu, DSP, trực quan hóa và ML
├── docs/                # Hướng dẫn NeuroScope, báo cáo Word và tài liệu thiết kế
│   ├── reports/         # Báo cáo Word
│   ├── slides/          # Sơ đồ PowerPoint
│   └── specs/           # Đặc tả và kế hoạch NeuroScope
├── scripts/             # Ứng dụng Streamlit, benchmark và kiểm thử trình duyệt
├── src/                 # Pipeline DSP, trích đặc trưng và kiến trúc mô hình nghiên cứu
├── models/              # Checkpoint đã lưu
├── results/             # Kết quả nghiên cứu CSV và JSON
├── figures/             # Biểu đồ và sơ đồ
├── tests/               # Kiểm thử Python
└── .streamlit/          # Cấu hình giao diện và máy chủ
```

---

## 2. Tổng hợp kết quả thực nghiệm (0% Data Leakage, 0% dùng MMSE/Tuổi/Giới tính)

### 2.1. Kết quả chính trên `Data/derivatives/` (chuẩn đối chiếu công bằng với văn liệu `ds004504`)

Tất cả 4 mô hình được đánh giá trên đúng cùng giao thức **Stratified Group 5-Fold CV** theo mã bệnh nhân (`participant_id`, 0% trùng lặp bệnh nhân giữa Train và Test), kèm kiểm định chống ăn may **5×5 Repeated CV (25 fold)** và **LOSO-88 đầy đủ (`--loso-full`)**:

| Mô hình | 5-Fold gốc 3-Class Acc / AUC | 5×5 Repeated CV 3-Class Acc / AUC | LOSO-88 (`--loso-full`) Acc / AUC | Recall FTD (5F / 5×5 / LOSO) | Binary AD vs CN (65 ĐT) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline 1) | 60.23% / 0.7493 | 60.00 ± 3.89% / 0.7538 | — | 34.8% / 41.7% / — | 80.00% (AUC 0.8582) |
| SVM — RBF (Baseline 2) | 62.50% / 0.7363 | 61.36 ± 4.47% / 0.7386 | — | 21.7% / 21.7% / — | 78.46% (AUC 0.8621) |
| Random Forest (Baseline 3) | 65.91% / 0.7321 | 60.00 ± 1.48% / 0.7325 | — | 26.1% / 22.6% / — | 75.38% (AUC 0.8716) |
| *`DICE-net` (IEEE Access 2023)* | — | — | — | — | *83.28% (LOSO)* |
| Pillar I: `BrainNetCNN` (đơn trụ cột) | 68.18% / 0.8333 | 65.45 ± 2.06% / 0.8103 | 63.64% / 0.8115 | 69.6% / 57.4% / 60.9% | 84.62% (AUC 0.9090) |
| **Pillar II: `MS-RDCNet-CSD` (đơn trụ cột)** | 67.05% / 0.8625 | 67.73 ± 0.62% / **0.8470** | **75.00% (66/88) / 0.8629** | 47.8% / **59.1%** / **69.6%** | 86.15% (AUC 0.8985) |
| **`HyperBrainNet` (Đề xuất 50/50 — PyTorch GPU)** | **68.18% / 0.8646** | **68.86 ± 2.36% / 0.8427** | 67.05% / 0.8520 | **60.9%** / **59.1%** / 52.2% | **87.69% (BalAcc 88.22%, AUC 0.9071)** |

### 2.2. Đối chứng minh bạch: Tín hiệu `Raw → Tự lọc DSP Phần 2` vs `Data/derivatives/` ([`results/dsp_raw_vs_derivatives_benchmark.json`](results/dsp_raw_vs_derivatives_benchmark.json))

Chạy song song trên đúng cùng 5 phép chia bệnh nhân bằng chuỗi lọc tự xây dựng ở Phần 2 (`Data/sub-0XX/eeg/*.set` → **Notch 50 Hz → Butterworth 0.5–45 Hz → CAR → Auto FastICA**, 34.220 epoch):

| Mô hình (cùng 5 Fold) | Raw tự lọc DSP: 3-Class Acc / AUC | Derivatives: 3-Class Acc / AUC | Raw tự lọc DSP: AD vs CN Acc / AUC | Derivatives: AD vs CN Acc / AUC |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 63.64% / 0.7667 | 60.23% / 0.7493 | 83.08% / 0.8927 | 80.00% / 0.8582 |
| SVM (RBF) | 64.77% / 0.7641 | 62.50% / 0.7363 | 81.54% / 0.8726 | 78.46% / 0.8621 |
| Random Forest | 63.64% / 0.7677 | 65.91% / 0.7321 | 78.46% / 0.8477 | 75.38% / 0.8716 |
| Pillar II (`MS-RDCNet-CSD`) | **70.45% / 0.8374** | 67.05% / 0.8625 | 84.62% / **0.9511** | 86.15% / 0.8985 |
| **`HyperBrainNet` (50/50)** | 65.91% / 0.8239 | **68.18% / 0.8651** | **87.69% (BalAcc 88.89%) / 0.9406** | **87.69% / 0.9119** |

### Kiểm định ý nghĩa thống kê, XAI & Tái lập
- **Friedman Test (5 Folds, 4 mô hình):** 3-Class Macro-AUC $\chi^2 = 9.720,\; p = 0.0211 < 0.05$ (`HyperBrainNet` xếp hạng #1 trên 5/5 fold).
- **Paired Stratified Bootstrap ROC-AUC ($B = 10{,}000,\; N = 88$):** `HyperBrainNet` vượt trội **có ý nghĩa thống kê rất cao ($p < 0.001$)** trước cả 3 Baseline (`vs LR: +0.1154, p = 0.0004`; `vs SVM: +0.1283, p = 0.0001`; `vs RF: +0.1326, p = 0.0001`). Trên AD vs CN, Exact McNemar thắng có ý nghĩa trước Random Forest ($p = 0.0386 < 0.05$).
- **Giải thích XAI & Tương quan lâm sàng:** Branch Attention tập trung **45.3%** vào Multi-Reference Riemannian SPD (trục `Dem vs CN`) và **73.6%** vào độ biến thiên động lực học `dFC/Complexity Metastability` (trục `AD vs FTD`); xác suất $P(\text{Dementia})$ tương quan nghịch chặt với thang điểm MMSE (**Spearman $\rho = -0.5996,\; p = 6.71 \times 10^{-10}$**).
- **Nhật ký huấn luyện & Tái lập 100%:** **9.600 dòng** log từng epoch/fold tại [`results/hyperbrainnet_training_logs.csv`](results/hyperbrainnet_training_logs.csv) ([`fig19`](figures/fig19_hyperbrainnet_learning_curves.png)); 10 checkpoint đa seed (`58.2 MB`) tải an toàn bằng `src/inference.py` khớp OOF với sai số $\le 5 \times 10^{-5}$.

---

## 3. Hướng dẫn tải dữ liệu & tái lập thực nghiệm

Xem [mục NeuroScope](#4-neuroscope--ứng-dụng-trình-diễn-eeg) để chạy app bằng các checkpoint đã có.

Tập dữ liệu gốc (~5.38 GB) được loại trừ khỏi Git theo quy chuẩn dung lượng và có thể tải miễn phí từ **OpenNeuro `ds004504`** (giấy phép CC0):

```bash
# Cách 1: AWS S3 CLI (tốc độ cao, không cần tài khoản AWS)
aws s3 sync --no-sign-request s3://openneuro.org/ds004504 "./Data"

# Cách 2: openneuro-py
pip install openneuro-py
openneuro-py download --dataset ds004504 --target-dir "./Data"
```

Cài đặt môi trường, kiểm thử và tái lập toàn bộ kết quả:

```bash
pip install -r requirements.txt

# 1. Kiểm thử tự động khả năng tái lập (không cần tải bộ dữ liệu)
#    Các test còn lại thuộc NeuroScope, chạy trong môi trường requirements.lock (Python 3.12+)
python -m pytest tests/test_reproducibility.py -q

# 2. Chạy tuần tự 4 Notebook (Notebook 04 tự dựng cache từ Data/derivatives/)
#    EEG_Data_Analysis.ipynb -> 02_DSP_Preprocessing.ipynb -> 03_Signal_Visualization_Topomap.ipynb -> 04_ML_DL_and_Statistics.ipynb

# 3. (Tùy chọn) Tái lập bảng kiểm định đa giao thức 5x5 CV + LOSO-88 đầy đủ trên GPU
python -m src.multiprotocol --loso-full --device cuda --jobs 8 --gpu-jobs 3

# 4. (Tùy chọn) Tái lập đối chứng Raw tự lọc DSP (Phần 2) vs Data/derivatives/
python -m src.dsp_raw_audit --jobs 6 --device cuda
```

---

Bốn notebook nằm trong [notebooks/](notebooks/) và tự tìm `src/`, `Data/` ở gốc dự án. Nếu chạy từ thư mục khác, đặt biến môi trường `DSP_PROJECT_DIR` trỏ tới gốc dự án.

## 4. NeuroScope · Ứng dụng trình diễn EEG

[Hướng dẫn cài đặt và chạy NeuroScope](docs/NEUROSCOPE.md) · [Kịch bản demo](docs/DEMO.md) · [Hợp đồng tích hợp DSP và AI](docs/INTEGRATION.md).

**Chạy nhanh:** bấm đúp `NeuroScope.bat` trên Windows, `bash neuroscope.sh` trên Linux/macOS/WSL, hoặc `docker compose up --build`. Tạo gói ZIP để mang đi demo bằng `python scripts/package.py`. App nhận tệp `.set` và `.edf`, và hiển thị bản đồ XAI của HyperBrainNet sau khi phân loại.

Từ thư mục gốc, sau khi kích hoạt môi trường NeuroScope, chạy `python -m streamlit run scripts/app.py` và mở [localhost:8501](http://localhost:8501). NeuroScope đọc DSP, checkpoint và bảng dự đoán của nhóm. Trang **Đánh giá** mở được ngay với kết quả đã lưu của 88 người. Để chạy suy luận trên CPU, dùng môi trường trong `requirements.lock` và chọn **Derivatives** của ds004504. Với mẫu `sub-010` đã đặt trong `Data/`, bấm **Mở EEG thật** → **Phân loại AI** → **Chạy phân loại**.

HyperBrainNet có 5 fold cho mỗi bài toán ba lớp và AD/CN. [Mã suy luận của nhóm](src/inference.py) sử dụng đủ 3 seed ở nhánh I và 5 seed cho mỗi trục ở nhánh II. Mục Đánh giá hiển thị riêng đối chứng Raw DSP với Derivatives và kết quả 5×5 CV, LOSO-88. Ba baseline có checkpoint fold 0. AI Preview chỉ minh họa giao diện.
