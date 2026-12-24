# Prediksi Performa Pemain Fantasy Premier League pada Budaya Fantasy Football Menggunakan Feedforward Neural Network dan XGBoost dengan Explainable AI (SHAP)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/Course-UAP%20Machine%20Learning%20UMM-green.svg)]()

**Nama:** Muchammad Rifqi Dzaki Arrafi  
**NIM:** 202310370311441  
**Kelas:** Machine Learning 7C — Laboratorium Informatika, Universitas Muhammadiyah Malang  
**Tema:** Culture (Pop & Sports Culture)  
**Tipe Data:** Tabular Data  

---

## 1. Project Description

### Latar Belakang
Sepak bola—khususnya **Premier League**—bukan sekadar olahraga, melainkan salah satu fenomena **budaya populer global (*global pop & sports culture*)** yang melekat kuat dalam kehidupan sosial masyarakat modern, mulai dari identitas komunitas suporter, tradisi menonton pertandingan setiap akhir pekan (*matchday culture*), hingga diskursus lintas negara di media sosial. Seiring perkembangan teknologi, budaya sepak bola tersebut berevolusi menjadi **budaya olahraga digital (*digital sports & gaming culture*)** melalui **Fantasy Premier League (FPL)**, yang kini dimainkan oleh lebih dari 10 juta manajer aktif di seluruh dunia, termasuk komunitas besar di Indonesia.

Dalam ekosistem budaya populer ini, terbentuk tradisi mingguan di mana jutaan penggemar berkompetisi melalui *mini-league* antar teman, kampus, maupun komunitas daring, serta berdiskusi intensif menjelang tenggat waktu (*deadline*) setiap pekan (*Gameweek* / GW) untuk menentukan pilihan pemain, kapten, dan transfer yang berpotensi menghasilkan poin tinggi (*High Return*, yaitu `total_points >= 6` pada Gameweek berikutnya). **Oleh karena itu, proyek ini masuk ke dalam tema Culture karena mengangkat dinamika sosial, tradisi komunitas, dan pola pengambilan keputusan dari salah satu fenomena budaya populer olahraga digital (*global pop & digital sports culture*) terbesar di dunia.**

Meskipun antusiasme komunitas sangat tinggi, keputusan manajer FPL yang hanya mengandalkan intuisi atau tren media sosial sering kali menghasilkan bias. Proyek ini hadir untuk menjembatani budaya komunitas FPL dengan pendekatan berbasis data melalui pengembangan **aplikasi AI berbasis web** yang memprediksi probabilitas seorang pemain FPL mencetak **High Return pada Gameweek berikutnya** berdasarkan statistik performa historis (*rolling form*), nilai pasar, kepemilikan (*ownership*), dan karakteristik jadwal pertandingan berikutnya.

### Tujuan Pengembangan
1. Membangun pipeline pengolahan data tabular multi-musim FPL bebas *data leakage* dengan 18 fitur inti (*rolling form* 3 & 5 GW + konteks jadwal `GW t+1`) serta pembagian data kronologis (*time-based split*).
2. Melatih, menyetel (*hyperparameter tuning*), dan membandingkan performa dua model berbeda pada data tabular: **Feedforward Neural Network (PyTorch FNN)** dan **XGBoost** (plus eksperimen **Soft-Voting Ensemble**).
3. Menyediakan interpretabilitas prediksi global maupun lokal berbasis **Explainable AI (SHAP)** agar pengguna memahami alasan di balik prediksi setiap pemain.
4. Men-deploy model ke dalam aplikasi web interaktif 4 tab menggunakan **Streamlit** (*Prediksi & SHAP + Simulasi What-If*, *FPL Scout Top Rekomendasi*, *Evaluasi Model*, dan *Metodologi*).

### Sumber & Audit Dataset
- **Repositori:** [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League)
- **File yang Digunakan:** `merged_gw.csv` dari 3 musim lengkap terbaru (`2023-24`, `2024-25`, `2025-26`), diunduh secara *reproducible* melalui `src/download_data.py`.
- **Pembersihan & Rekayasa Data (`src/features.py`):**
  - Menghapus 322 baris non-pemain (`position == 'AM'`, chip *Assistant Manager* musim `2024-25`).
  - Menyatukan ID kanonik pemain (`element`) dan mengagregasi *Double Gameweek* per `(season, element, GW)`.
  - Membangun **18 fitur inti** tanpa *data leakage* (profil & harga, *rolling* 3 GW & 5 GW untuk poin/menit/starter/xG/xA/xGI/xGC/BPS/ICT, momentum GW terakhir, *net transfer*, kandang/tandang GW berikutnya, serta rata-rata kebobolan lawan pada 5 laga sebelum `GW t+1`).
- **Karakteristik Dataset Final (Terverifikasi):**
  - Jumlah baris mentah gabungan: **87.087 baris**
  - Jumlah baris berlabel siap latih (`GW t -> GW t+1`): **82.509 baris** *(PASS syarat minimal 50.000 data tabular, 0% augmentasi, 0 missing values)*
  - Jumlah kolom irisan asli di 3 musim: **42 kolom** → direkayasa menjadi **18 fitur inti** *(PASS syarat minimal 12 kolom)*
  - Distribusi target (`next_gw_points >= 6`): **5.830 High Return (7,07%)** vs **76.679 Non-High Return (92,93%)**
- **Pembagian Data Kronologis (*Time-Based Split*):**
  - **Train:** Musim `2023-24` penuh + `2024-25` GW 1–28 (**47.317 baris**, 7,12% High Return)
  - **Validation:** Musim `2024-25` GW 29–37 (**6.695 baris**, 6,90% High Return) — untuk *hyperparameter tuning*, *early stopping*, dan optimasi *decision threshold*
  - **Test:** Seluruh musim baru `2025-26` (**28.497 baris**, 7,01% High Return) — evaluasi *out-of-sample* murni

![Distribusi Target dan Posisi](reports/figures/01_target_distribution_and_positions.png)

---

## 2. Installation Steps

### Prasyarat
- Python 3.10 atau lebih baru
- Git

### Langkah Instalasi & Menjalankan Aplikasi Lokal

1. **Clone repositori ini:**
   ```bash
   git clone https://github.com/rifqidzaki/UAP-ML-FPL-High-Return.git
   cd UAP-ML-FPL-High-Return
   ```

2. **Buat dan aktifkan virtual environment (disarankan):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. **Instal seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan aplikasi web Streamlit (model terlatih sudah tersedia di `models/`):**
   ```bash
   streamlit run app/streamlit_app.py
   ```

5. *(Opsional)* **Reproduksi ulang unduh data, feature engineering, dan training dari nol:**
   ```bash
   python -m src.download_data
   python -m src.features
   python -m src.train
   ```

---

## 3. Model Description

Proyek ini membandingkan dua paradigma pemodelan berbeda untuk klasifikasi biner pada data tabular *imbalanced*, ditambah satu eksperimen *Soft-Voting Ensemble*:

1. **Feedforward Neural Network (PyTorch FNN / MLP)** — `src/model_fnn.py`
   - **Preprocessing (fit pada Train saja):** *One-Hot Encoding* untuk posisi (`GK/DEF/MID/FWD`), `StandardScaler` untuk fitur numerik reguler, serta `PowerTransformer (Yeo-Johnson)` untuk fitur berekor panjang (`selected`, `transfers_balance`).
   - **Arsitektur terbaik (hasil tuning 5 konfigurasi):** 3 *hidden layers* `(128 → 64 → 32)` dengan `BatchNorm1d`, aktivasi `ReLU`, dan `Dropout(0.25)`.
   - **Pelatihan & Penanganan Imbalance:** Optimizer `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `ReduceLROnPlateau`, *early stopping* (terbaik di epoch 15), serta `BCEWithLogitsLoss(pos_weight=13.04)` yang dilanjutkan dengan **kalibrasi *prior-shift* analitis** ($\text{logit}(p_{\text{cal}}) = \text{logit}(p_w) - \ln(w)$) agar probabilitas tetap terkalibrasi secara akurat.

2. **XGBoost (Extreme Gradient Boosting)** — `src/train.py`
   - **Konfigurasi terbaik (hasil tuning 6 konfigurasi):** `tree_method="hist"`, `max_depth=3`, `learning_rate=0.05`, `min_child_weight=10`, `subsample=0.85`, `colsample_bytree=0.85`, `reg_lambda=2.0`, `scale_pos_weight=1.0`, dengan *early stopping* berbasis `aucpr` pada Validation Set (berhenti optimal di iterasi ke-222).
   - **Explainable AI:** Menggunakan `shap.TreeExplainer` secara eksak untuk interpretabilitas global maupun lokal per pemain secara *real-time* di aplikasi web.

3. **Soft-Voting Ensemble (Bonus Eksperimen — 50% FNN + 50% XGBoost)**
   - Menggabungkan probabilitas terkalibrasi dari FNN dan XGBoost dengan bobot rata-rata untuk menurunkan varians dan meningkatkan akurasi pemeringkatan pemain per Gameweek.

---

## 4. Results and Analysis

### Tabel Perbandingan Performa Model (Test Set Musim `2025-26`, $N = 28.497$)

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score | Top-10 Hit/GW | Avg Pts Top-10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Feedforward Neural Network (FNN)** | 0.2074 | **0.8713** | **0.2626** | 0.4617 | 0.3348 | 0.8640 | 0.2680 | 0.0562 | 37.6% | 4.73 |
| **XGBoost** | 0.1867 | 0.8588 | 0.2602 | 0.5498 | 0.3533 | 0.8652 | 0.2714 | 0.0561 | 35.7% | 4.72 |
| **Soft-Voting Ensemble (FNN + XGB)** | 0.1822 | 0.8544 | 0.2569 | **0.5688** | **0.3540** | **0.8662** | **0.2721** | **0.0560** | **38.1%** | **4.82** |

### Analisis Perbandingan & Temuan Kunci
1. **Generalisasi Lintas Musim Tanpa *Overfitting*:** Performa pada *Validation Set* akhir `2024-25` (ROC-AUC XGBoost `0.8677`, FNN `0.8670`) hampir identik dengan *Test Set* musim baru `2025-26` (XGBoost `0.8652`, FNN `0.8640`)—selisih hanya ~0,0025. Hal ini membuktikan pipeline fitur bebas *data leakage* dan mampu menggeneralisasi pada musim yang belum pernah dilihat.
2. **XGBoost vs FNN:** Pada perbandingan dua model tunggal, **XGBoost** unggul pada **F1-Score (`0.3533` vs `0.3348`)**, **Recall (`54,98%` vs `46,17%`)**, **ROC-AUC (`0.8652` vs `0.8640`)**, dan **PR-AUC (`0.2714` vs `0.2680`, 3,87× di atas baseline 0,0701)** karena struktur *decision tree* lebih tajam menangkap interaksi ambang batas pada data tabular. Di sisi lain, **PyTorch FNN** unggul pada **Accuracy (`87,13%`)**, **Precision (`26,26%`)**, serta **Precision@Top-10/GW (`37,6%` vs `35,7%`)**.
3. **Keunggulan Soft-Voting Ensemble:** Menggabungkan kedua arsitektur menghasilkan performa terbaik secara keseluruhan pada **F1-Score (`0.3540`)**, **ROC-AUC (`0.8662`)**, **PR-AUC (`0.2721`)**, **Brier Score (`0.0560`)**, serta **Top-10 Hit Rate per Gameweek sebesar `38,1%`** (**5,4×** lebih tinggi daripada peluang acak `7,01%`, dengan rata-rata **4,82 poin aktual** per pemain).
4. **Interpretasi Explainable AI (SHAP):** Lima faktor paling berpengaruh secara global adalah **Rata-rata Menit Bermain (3 GW)** (`mean |SHAP| = 0.971`), **Kepemilikan (`selected`)** (`0.351`), **Harga Pemain (`value`)** (`0.313`), **Poin GW Terakhir** (`0.291`), dan **Rata-rata ICT Index (3 GW)** (`0.256`), diikuti oleh `xG (5 GW)`, **Kebobolan Lawan (5 Laga)**, dan **Main Kandang (`next_was_home`)**. Pola arah SHAP juga konsisten dengan aturan FPL—misalnya posisi `DEF` mendapat dorongan positif karena peluang poin *clean sheet* (+4 poin) yang memudahkan bek mencapai ambang ≥ 6 poin.

### Visualisasi Evaluasi & Explainable AI (SHAP)

| Perbandingan Metrik | ROC & Precision-Recall Curve |
| :---: | :---: |
| ![Model Metrics Comparison](reports/figures/05_model_metrics_comparison.png) | ![ROC and PR Curves](reports/figures/04_roc_and_pr_curves.png) |

| Confusion Matrix (Test Set 2025-26) | FNN Learning Curve |
| :---: | :---: |
| ![Confusion Matrices](reports/figures/03_confusion_matrices.png) | ![FNN Training Curves](reports/figures/02_fnn_training_curves.png) |

| Global SHAP Beeswarm | Top 15 Global SHAP Feature Importance |
| :---: | :---: |
| ![SHAP Summary Beeswarm](reports/figures/06_shap_summary_beeswarm.png) | ![SHAP Feature Importance](reports/figures/07_shap_feature_importance.png) |

---

## 5. Live Demo Link

- **Aplikasi Web (Streamlit Community Cloud):** *[Siap dideploy dari branch `main` dengan entry point `app/streamlit_app.py` — link akan ditempel segera setelah aktif]*

---

## Struktur Proyek

```text
UAP-ML-FPL-High-Return/
├── .streamlit/
│   └── config.toml                          # Tema Light Editorial Football Analytics
├── app/
│   └── streamlit_app.py                     # Aplikasi web 4 tab (Prediksi+SHAP, Scout, Eval, Metodologi)
├── data/
│   ├── raw/                                 # Dataset mentah 3 musim (diunduh via src/download_data.py)
│   └── processed/                           # Dataset bersih 18 fitur (dihasilkan via src/features.py)
├── models/
│   ├── fnn_model.pt                         # Bobot PyTorch FNN terlatih
│   ├── fnn_scaler.joblib                    # ColumnTransformer FNN (StandardScaler + Yeo-Johnson)
│   ├── xgb_model.json                       # Model XGBoost terlatih
│   ├── metrics_summary.json                 # Metrik Val/Test & log hyperparameter tuning
│   ├── shap_global_importance.json          # Peringkat global SHAP
│   ├── dataset_summary.json                 # Ringkasan audit dataset & time-based split
│   ├── test_season_2025_26.csv.gz           # Data fitur musim 2025-26 untuk lookup & simulasi web
│   └── test_predictions_2025_26.csv.gz      # Prediksi out-of-sample 2025-26 untuk FPL Scout & ROC/PR
├── notebooks/
│   └── 01_fpl_high_return_experiment.ipynb  # Notebook eksperimen & visualisasi
├── reports/
│   └── figures/                             # 7 grafik resolusi tinggi (EDA, FNN, CM, ROC/PR, SHAP)
├── src/
│   ├── download_data.py                     # Pengunduhan & audit multi-musim vaastav/FPL
│   ├── features.py                          # Pipeline 18 fitur inti bebas data leakage + split
│   ├── preprocess.py                        # Encoding, FNN scaler, & prior-shift calibration
│   ├── model_fnn.py                         # Arsitektur PyTorch Feedforward Neural Network
│   ├── train.py                             # Tuning, training, evaluasi, & generator grafik SHAP
│   └── inference.py                         # Engine inferensi real-time & SHAP lokal untuk Streamlit
├── .gitignore
├── requirements.txt
└── README.md
```
