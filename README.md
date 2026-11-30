# Deteksi Penipuan Pembukaan Rekening Bank

Model yang memberi setiap pengajuan pembukaan rekening online sebuah **skor fraud** (probabilitas aplikasi adalah penipuan), dengan tujuan tangkap sebanyak mungkin penipu sambil membatasi paling banyak **5% pelanggan jujur yang ditandai** (FPR ≤ 5%). Metrik utama: **TPR pada FPR = 5%** pada data validasi.

## Data
- Sumber: Kaggle **Bank Account Fraud (BAF)**, varian **Base** saja (`sgpjesus/bank-account-fraud-dataset-neurips-2022`).
- Digunakan hanya baris dengan `month` dalam {0, 1, 2, 3}: **547.975 baris**, tingkat fraud **0,97%** (5.288 dari 547.975).
- Kolom label: `fraud_bool` (1 = penipuan, 0 = jujur). File mentah di `data/raw/Base.csv` tidak diubah.

## Cara menjalankan
1. Buat dan aktifkan virtual environment, lalu `pip install -r requirements.txt`.
2. Letakkan `Base.csv` di `data/raw/`.
3. Buka `notebooks/fraud_detection.ipynb`, pilih kernel yang sesuai, lalu **Kernel → Restart & Run All**. Tidak ada error.
4. Atau jalankan dari baris perintah: `jupyter nbconvert --to notebook --execute notebooks/fraud_detection.ipynb --output notebooks/fraud_detection.ipynb`.

## Metode
Pipeline preprocessing (`ColumnTransformer` → imputasi median/modus, penanganan kode `-1` sebagai missing, one-hot encoding) digabungkan dengan **HistGradientBoostingClassifier** dari scikit-learn. Hyperparameter dicari dengan **RandomizedSearchCV (4 kandidat × 2-fold CV)** hanya pada data latih. Dibandingkan dengan baseline **Logistic Regression** dan **Random Forest**.

## Mengapa metode ini
Cocok untuk data tabel bercampur numerik dan kategorik, menangani missing values, cepat dilatih di laptop, dan bekerja dengan bobot kelas. Hasil validasi (ROC-AUC): HistGradientBoostingClassifier 0,9076, Random Forest 0,8948, Logistic Regression 0,8912. HistGradientBoostingClassifier dipilih sebagai model utama karena TPR@FPR5 tertinggi.

## Pembagian data
Berbasis waktu: latih pada bulan **0–2**, validasi pada bulan **3**. Pola fraud bergeser seiring waktu, sehingga pemilihan acak akan mencampur masa lalu dan masa depan dan memperlebih performa. Kolom `month` **tidak** digunakan sebagai fitur (hanya untuk pembagian), sehingga model tidak belajar efek kalender yang tidak akan terulang.

## Skor data validasi

| Model | TPR@FPR5 | ROC-AUC | PR-AUC |
|-------|----------|---------|--------|
| HistGradientBoostingClassifier (utama) | **0,5625** | 0,9076 | 0,1484 |
| Random Forest | 0,4986 | 0,8948 | 0,1183 |
| Logistic Regression | 0,5151 | 0,8912 | 0,1236 |

Metrik utama: TPR = **0,5625** pada ambang batas **0,051342** (dipilih pada validasi), FPR aktual **0,0498** (≤ 0,05). Dari 1.392 penipuan pada validasi, 783 tertangkap dan 609 terlewat; 7.445 dari 149.544 pelanggan jujur ditandai.

## File yang disimpan
- `models/fraud_model.joblib`: pipeline lengkap (preprocessing + model), dimuat dengan `joblib.load`.
- `models/threshold.json`: ambang batas dan skor validasi.
- `reports/`: grafik ROC validasi dan pentingnya fitur.

Contoh pemuatan: `pipe = joblib.load("models/fraud_model.joblib"); pipe.predict_proba(X)[:, 1]`.

## Keterbatasan
Data sintetik (dihasilkan GAN dari data bank nyata), hanya mencakup empat bulan, validasi hanya satu bulan, dan atribut terlindungi (usia, pendapatan, status pekerjaan) disebut hanya sebagai catatan keadilan — tidak digunakan untuk memutuskan. Belum diuji dalam produksi langsung. Hasil tugas tidak mewakili performa bank di dunia nyata.
