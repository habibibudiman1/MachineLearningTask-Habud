# 🍫 Chocolate Sales Revenue Prediction

Project Machine Learning untuk memprediksi **Revenue (USD)** penjualan cokelat berdasarkan berbagai fitur produk, harga, dan saluran penjualan menggunakan algoritma **Random Forest Regressor**.

---

## 📋 Daftar Isi

- [Gambaran Umum](#gambaran-umum)
- [Dataset](#dataset)
- [Fitur & Kolom](#fitur--kolom)
- [Instalasi](#instalasi)
- [Cara Menggunakan](#cara-menggunakan)
- [Model & Performance](#model--performance)
- [Struktur Project](#struktur-project)
- [Author](#author)

---

## 🎯 Gambaran Umum

Project ini bertujuan untuk:

- ✅ Melakukan **Exploratory Data Analysis (EDA)** pada data penjualan cokelat
- ✅ Membangun **model prediksi revenue** menggunakan Random Forest
- ✅ Mengoptimalkan model dengan **hyperparameter tuning**
- ✅ Membuat **aplikasi web interaktif** dengan Streamlit untuk prediksi real-time

---

## 📊 Dataset

**File:** `chocolate_sales_2025_dataset.csv`

Dataset berisi data penjualan cokelat dari tahun 2025 dengan informasi:

- **Numerical Columns:** Sale_ID, Price_USD, Units_Sold, Revenue_USD
- **Categorical Columns:** Product_Name, Chocolate_Type, Sales_Channel, Region, Season

**Total Data:** Ribuan record dengan berbagai variasi produk, harga, dan saluran penjualan.

---

## 🔧 Fitur & Kolom

### Fitur Numerik

| Kolom      | Deskripsi                |
| ---------- | ------------------------ |
| Sale_ID    | ID unik setiap penjualan |
| Price_USD  | Harga produk dalam USD   |
| Units_Sold | Jumlah unit terjual      |

### Fitur Kategorikal

| Kolom          | Deskripsi                                     |
| -------------- | --------------------------------------------- |
| Product_Name   | Nama produk cokelat                           |
| Chocolate_Type | Tipe cokelat (Dark, Milk, White, dll)         |
| Sales_Channel  | Saluran penjualan (Online, Retail, Wholesale) |
| Region         | Wilayah penjualan                             |
| Season         | Musim penjualan                               |

### Target Variable

| Kolom       | Deskripsi                                      |
| ----------- | ---------------------------------------------- |
| Revenue_USD | Total revenue dari penjualan (target prediksi) |

---

### Streamlit Web App (Prediksi Interactive)

```bash
streamlit run app.py
```

- Aplikasi akan otomatis membuka di browser: `http://localhost:8501`
- Masukkan input (Price, Units Sold, Product Type, dll)
- Klik "Predict Revenue" untuk mendapatkan prediksi

---

## 🤖 Model & Performance

### Algoritma yang Digunakan

1. **Random Forest Regressor** ⭐ (Model Terbaik)
   - Lebih baik untuk capturing non-linear relationships
   - Feature importance tersedia
   - Better generalization

2. **Linear Regression** (Baseline)
   - Model sederhana untuk comparison

### Model Artifacts (Disimpan untuk Streamlit App)

```
best_random_forest_model.pkl    # Model trained
scaler.pkl                       # StandardScaler untuk normalisasi
label_encoders.pkl               # Label Encoders untuk categorical features
```

---

## 📁 Struktur Project

```
MLtask/
├── MachineLearningTask_habibiipynb.ipynb    # Jupyter Notebook (EDA + Training)
├── app.py                                    # Streamlit Web Application
├── preprocessing_complete.py                 # (Optional) Data preprocessing script
├── chocolate_sales_2025_dataset.csv          # Dataset
├── best_random_forest_model.pkl              # Trained model
├── scaler.pkl                                # StandardScaler artifact
├── label_encoders.pkl                        # Label encoders artifact
├── README.md                                 # Dokumentasi ini
└── TODO.md                                   # Task tracking
```

---

## 📈 Workflow Project

```
1. DATA LOADING
   ↓
2. EXPLORATORY DATA ANALYSIS (EDA)
   - Distribution analysis (histograms)
   - Correlation matrix
   - Outlier detection (boxplots)
   - Categorical analysis
   ↓
3. DATA PREPROCESSING
   - Handling missing values
   - Removing duplicates
   - Feature encoding (categorical → numerical)
   - Feature scaling (StandardScaler)
   ↓
4. MODEL TRAINING
   - Train-Test Split (80-20)
   - Random Forest Regressor
   - Linear Regression (for comparison)
   - GridSearchCV for hyperparameter tuning
   ↓
5. MODEL EVALUATION
   - R² Score
   - Mean Squared Error (MSE)
   - Residual analysis
   - Feature importance
   ↓
6. DEPLOYMENT
   - Save model artifacts
   - Streamlit web app for predictions
```

---

## 📝 Output & Hasil

Notebook menampilkan:

- ✅ Distribution plots untuk numeric features
- ✅ Correlation heatmap
- ✅ Scatter plot (Price vs Revenue)
- ✅ Boxplots untuk outlier detection
- ✅ Feature importance chart
- ✅ Model performance metrics
- ✅ Residual plots

---

## 🛠️ Tech Stack

| Tool                 | Versi                     |
| -------------------- | ------------------------- |
| Python               | 3.8+                      |
| Pandas               | Data manipulation         |
| NumPy                | Numerical computing       |
| Scikit-learn         | Machine Learning models   |
| Matplotlib & Seaborn | Data visualization        |
| Joblib               | Model serialization       |
| Streamlit            | Web application framework |

---

## 📞 Catatan Penting

- **Model sudah dilatih** - File `.pkl` sudah tersedia, langsung bisa diprediksi
- **Streamlit app ready** - Jalankan `streamlit run app.py` untuk interface user-friendly
- **No missing dependencies** - Semua requirements sudah tercukupi

---

## ✨ Fitur Aplikasi Streamlit

- 🎯 **Input Form** - Masukkan detail penjualan
- 🔮 **Real-time Prediction** - Prediksi revenue instant
- 📊 **Model Information** - Info tentang model yang digunakan
- 💾 **Pre-trained Model** - Menggunakan best model dari training

---

## 📚 Referensi

- [Scikit-learn Documentation](https://scikit-learn.org)
- [Streamlit Documentation](https://docs.streamlit.io)
- [Pandas Documentation](https://pandas.pydata.org)

---
