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

Dalam ekosistem budaya populer ini, terbentuk tradisi mingguan di mana jutaan penggemar berkompetisi melalui *mini-league* antar teman, kampus, maupun komunitas daring, serta berdiskusi intensif menjelang tenggat waktu (*deadline*) setiap pekan (*Gameweek* / GW) untuk menentukan pilihan pemain, kapten, dan transfer yang berpotensi menghasilkan poin tinggi (*High Return*, misalnya `total_points >= 6` pada Gameweek berikutnya). **Oleh karena itu, proyek ini masuk ke dalam tema Culture karena mengangkat dinamika sosial, tradisi komunitas, dan pola pengambilan keputusan dari salah satu fenomena budaya populer olahraga digital (*global pop & digital sports culture*) terbesar di dunia.**

Meskipun antusiasme komunitas sangat tinggi, keputusan manajer FPL yang hanya mengandalkan intuisi atau tren media sosial sering kali menghasilkan bias. Proyek ini hadir untuk menjembatani budaya komunitas FPL dengan pendekatan berbasis data melalui pengembangan **aplikasi AI berbasis web** yang memprediksi probabilitas seorang pemain FPL mencetak **High Return pada Gameweek berikutnya** berdasarkan statistik performa historis (*rolling form*), nilai pasar, kepemilikan (*ownership*), dan karakteristik jadwal pertandingan berikutnya.

### Tujuan Pengembangan
1. Membangun pipeline pengolahan data tabular multi-musim FPL bebas *data leakage* dengan fitur *rolling/lag* dan pembagian data berbasis waktu (*time-based split*).
2. Membandingkan performa dua model berbeda pada data tabular: **Feedforward Neural Network (FNN / MLP)** dan **XGBoost**.
3. Menyediakan interpretabilitas prediksi berbasis **Explainable AI (SHAP)** agar pengguna dapat memahami alasan di balik prediksi model.
4. Men-deploy model ke dalam aplikasi web interaktif menggunakan **Streamlit**.

### Sumber Dataset
- **Repositori:** [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League)
- **File yang Digunakan:** `merged_gw.csv` dari 3 musim terbaru lengkap (`2023-24`, `2024-25`, `2025-26`), diunduh secara *reproducible* melalui `src/download_data.py`.
- **Karakteristik Dataset (Terverifikasi):**
  - Jumlah baris mentah gabungan: **87.087 baris**
  - Jumlah baris berlabel siap latih (setelah agregasi *Double Gameweek* & *target shift* `GW t+1` per musim): **82.796 baris** *(memenuhi syarat minimal 50.000 data tabular)*
  - Jumlah kolom irisan yang konsisten di 3 musim: **42 kolom** *(memenuhi syarat minimal 12 kolom, termasuk metrik analitik `expected_goals`, `expected_assists`, `expected_goal_involvements`, `expected_goals_conceded`)* + fitur rekayasa (*rolling form* & info jadwal GW berikutnya)
  - Target (`high_return_next_gw`): Klasifikasi biner (`1` jika `next_gw_points >= 6` sebanyak **5.966 baris / 7,21%**, `0` jika `< 6` sebanyak **76.830 baris / 92,79%**)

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

4. **Jalankan aplikasi web Streamlit:**
   ```bash
   streamlit run app/streamlit_app.py
   ```

---

## 3. Model Description

Proyek ini membandingkan dua arsitektur model yang berbeda untuk tugas klasifikasi data tabular:

1. **Feedforward Neural Network (FNN / Multi-Layer Perceptron)**
   - Arsitektur jaringan saraf tiruan *deep learning* berlapis (*Dense / Linear* + *BatchNorm* + *ReLU* + *Dropout*) untuk mempelajari pola non-linear antar fitur statistik pemain dan jadwal pertandingan.
   - Menggunakan normalisasi fitur (*StandardScaler*), *class weighting* / *BCEWithLogitsLoss* untuk menangani ketidakseimbangan kelas (*class imbalance*), serta *early stopping*.

2. **XGBoost (Extreme Gradient Boosting)**
   - Model *gradient boosted decision trees* yang sangat kuat untuk data tabular terstruktur dengan interaksi fitur yang kompleks.
   - Dilakukan *hyperparameter tuning* (`max_depth`, `learning_rate`, `n_estimators`, `subsample`, `colsample_bytree`, `scale_pos_weight`) dan analisis interpretabilitas menggunakan **SHAP (TreeExplainer)**.

---

## 4. Results and Analysis

> *Bagian ini akan diperbarui secara otomatis setelah proses pengunduhan dataset, feature engineering, pelatihan model, dan evaluasi selesai.*

### Tabel Perbandingan Performa Model (Test Set — Time-Based Split)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Feedforward Neural Network (FNN)** | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **XGBoost** | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### Visualisasi Evaluasi & Explainable AI (SHAP)
- Confusion Matrix & ROC / Precision-Recall Curve akan disimpan pada folder `reports/figures/`.
- SHAP Summary Plot & Waterfall Explanation akan ditampilkan pada laporan dan aplikasi web.

---

## 5. Live Demo Link

- **Aplikasi Web (Streamlit Community Cloud):** *[Akan diperbarui setelah deployment]*

---

## Struktur Proyek

```text
UAP-ML-FPL-High-Return/
├── app/
│   └── streamlit_app.py      # Aplikasi web interaktif Streamlit + XAI (SHAP)
├── data/
│   ├── raw/                  # Dataset mentah multi-musim dari vaastav/FPL
│   └── processed/            # Dataset bersih & hasil feature engineering
├── models/                   # Bobot model terlatih (FNN & XGBoost) + preprocessor
├── notebooks/                # Eksperimen EDA, preprocessing, training, & evaluasi
├── reports/
│   └── figures/              # Grafik evaluasi (ROC, Confusion Matrix, SHAP)
├── src/                      # Modul Python (data loader, feature engineering, training)
├── .gitignore
├── requirements.txt
└── README.md
```
