# DSP Final Project — Xử lý Tín hiệu Điện não đồ (EEG), Trực quan hóa Topomap và Phân loại Suy giảm Trí nhớ với `HyperBrainNet`

Đồ án môn học **Xử lý Tín hiệu Số (Digital Signal Processing — DSP)** xây dựng trọn vẹn chuỗi xử lý tín hiệu điện não đồ (EEG), phân tích phổ / thời gian–tần số / bản đồ địa hình não (Topomap) / kết nối chức năng, và phân loại suy giảm trí nhớ (**Alzheimer — AD**, **Sa sút trí tuệ trán–thái dương — FTD**, **Đối chứng khỏe mạnh — CN**) trên tập dữ liệu lâm sàng **OpenNeuro `ds004504`** (88 đối tượng, 19 kênh chuẩn 10–20, $f_s = 500\text{ Hz}$).

![HyperBrainNet Architecture](figures/fig_model_hyperbrainnet_diagram.png)

---

## 1. Cấu trúc dự án

```text
DSP-Final-Project/
├── EEG_Data_Analysis.ipynb                  # Phần 1: Phân tích khám phá dữ liệu (EDA) OpenNeuro ds004504
├── 02_DSP_Preprocessing.ipynb               # Phần 2: Lọc nhiễu DSP (Notch 50Hz, Butterworth 0.5-45Hz, CAR, FastICA)
├── 03_Signal_Visualization_Topomap.ipynb    # Phần 3: Welch PSD, STFT, Morlet CWT, Topomap + FDR, Coherence
├── 04_ML_DL_and_Statistics.ipynb            # Phần 4: 3 Baseline + Deep Learning HyperBrainNet, Training Logs & XAI
├── src/
│   ├── dsp_pipeline.py                      # Chuỗi lọc số không méo pha, CAR, FastICA & phân đoạn epoch
│   ├── features.py                          # Trích xuất 275 đặc trưng DSP đa miền (dùng cho 3 Baseline)
│   ├── visualization.py                     # Hàm vẽ PSD, STFT/CWT, Topomap, mạng kết nối Coherence
│   ├── multiscale_features.py               # Trích xuất độc lập Surface Laplacian CSD, SPD, Microstates, dFC & Multi-Crop
│   ├── hyperbrainnet.py                     # Kiến trúc PyTorch GPU HyperBrainNet (BrainNetCNN + Dual-Axis MS-RDCNet-CSD)
│   └── eegnet.py                            # Kiến trúc EEGNet/Hybrid EEGNet thăm dò trước đó
├── models/                                  # Checkpoint 5-Fold của 3 Baseline và HyperBrainNet (3-class & AD vs CN)
├── results/                                 # Bảng kết quả CSV/JSON, dự đoán 88 ĐT & 7.400 dòng Training Logs
├── figures/                                 # Toàn bộ đồ thị 300 DPI (fig1..fig19) và sơ đồ khối hệ thống
├── Bao_cao_Do_an_DSP_EEG.docx               # Báo cáo đồ án hoàn chỉnh (27 trang, chuẩn học thuật)
├── Four_Models_Architecture_Diagrams.pptx   # Sơ đồ khối 3 Baseline & HyperBrainNet (PowerPoint chỉnh sửa được)
└── *_Diagram.pptx                           # 4 sơ đồ khối bộ lọc DSP (Notch, Butterworth SOS, CAR, FastICA)
```

---

## 2. Tổng hợp kết quả thực nghiệm (0% Data Leakage, 0% dùng MMSE/Tuổi/Giới tính)

Tất cả 4 mô hình được đánh giá trên đúng cùng giao thức **Stratified Group 5-Fold Cross-Validation** theo mã bệnh nhân (`participant_id`, 0% trùng lặp bệnh nhân giữa Train và Test):

| Mô hình | 3-Class OOF Acc (%) | 3-Class BalAcc (%) | 3-Class Macro-F1 (%) | 3-Class Macro-AUC | Recall AD / FTD / CN (%) | Binary AD vs CN (65 ĐT) | Dem vs CN AUC (88 ĐT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline 1) | 60.23 | 57.73 | 57.62 | 0.7493 | 69.4 / 34.8 / 69.0 | 80.00% (AUC 0.8582) | 0.8667 |
| SVM — RBF (Baseline 2) | 62.50 | 58.46 | 56.88 | 0.7363 | 77.8 / 21.7 / 75.9 | 78.46% (AUC 0.8621) | 0.8521 |
| Random Forest (Baseline 3) | 65.91 | 61.98 | 60.93 | 0.7321 | 80.6 / 26.1 / 79.3 | 75.38% (AUC 0.8716) | 0.8597 |
| *`DICE-net` (IEEE Access 2023)* | — | — | — | — | — | *83.28% (LOSO)* | — |
| **`HyperBrainNet` (Đề xuất — PyTorch GPU)** | **71.59** | **71.25** | **70.66** | **0.8610** | **66.7 / 60.9 / 86.2** | **86.15%** *(Trụ cột đơn: **87.69%**)* / **AUC 0.9157** | **0.9281** |

### Kiểm định ý nghĩa thống kê & XAI
- **Friedman Test (5 Folds, 4 mô hình):** Balanced Accuracy $\chi^2 = 9.813,\; p = 0.0202 < 0.05$; Macro-AUC $\chi^2 = 9.720,\; p = 0.0211 < 0.05$ (`HyperBrainNet` xếp hạng #1 trên 5/5 fold).
- **Paired Stratified Bootstrap ROC-AUC ($B = 10{,}000,\; N = 88$):** `HyperBrainNet` vượt trội **có ý nghĩa thống kê rất cao ($p < 0.001$)** trước cả 3 Baseline (`vs LR: +0.1117, p = 0.0006`; `vs SVM: +0.1246, p = 0.0001`; `vs RF: +0.1289, p = 0.0001`).
- **Kiểm chứng đa giao thức chống ăn may:** `5×5 Repeated CV (25 fold)` đạt `67.73 ± 2.11%` (Trụ cột II `MS-RDCNet-CSD`: `69.77 ± 3.49%`); chuẩn vàng **LOSO-88** đạt **`72.73%` Acc / `72.47%` BalAcc / `72.11%` Macro-F1 / FTD Recall `65.2%`** (vượt mốc leakage-safe LOSO `70.45%`).
- **Giải thích XAI & Tương quan lâm sàng:** Branch Attention tự động tập trung **45.0%** vào Multi-Reference Riemannian SPD (trục `Dem vs CN`) và **72.6%** vào độ biến thiên động lực học `dFC/Complexity Metastability` (trục `AD vs FTD`); xác suất $P(\text{Dementia})$ tương quan nghịch rất chặt với thang điểm MMSE (**Spearman $\rho = -0.6172,\; p = 1.51 \times 10^{-10}$**).
- **Nhật ký huấn luyện đầy đủ:** 7.400 dòng log từng epoch/fold được lưu tại [`results/hyperbrainnet_training_logs.csv`](results/hyperbrainnet_training_logs.csv) và trực quan hóa ở [`figures/fig19_hyperbrainnet_learning_curves.png`](figures/fig19_hyperbrainnet_learning_curves.png).

---

## 3. Hướng dẫn tải dữ liệu & tái lập thực nghiệm

Tập dữ liệu gốc (~5.38 GB) được loại trừ khỏi Git theo quy chuẩn dung lượng và có thể tải miễn phí từ **OpenNeuro `ds004504`** (giấy phép CC0):

```bash
# Cách 1: AWS S3 CLI (tốc độ cao, không cần tài khoản AWS)
aws s3 sync --no-sign-request s3://openneuro.org/ds004504 "./Data"

# Cách 2: openneuro-py
pip install openneuro-py
openneuro-py download --dataset ds004504 --target-dir "./Data"
```

Cài đặt môi trường Python và chạy tuần tự các Notebook:

```bash
pip install -r requirements.txt
```

Chạy theo thứ tự: `EEG_Data_Analysis.ipynb` → `02_DSP_Preprocessing.ipynb` → `03_Signal_Visualization_Topomap.ipynb` → `04_ML_DL_and_Statistics.ipynb`.
