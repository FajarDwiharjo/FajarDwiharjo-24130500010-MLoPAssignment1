# Keputusan Desain (D1 - D5)

File ini mencatat keputusan desain untuk tugas "Export Model and Serve Fraud Scoring API (/predict)".

## D1. Model family dan nama

**Keputusan:** `HistGradientBoostingClassifier` dari `sklearn.ensemble`, nama model `"fraud-hgb"`.

**Alasan:** Respons yang diharapkan menggunakan `"model_name": "fraud-hgb"` (HGB = HistGradientBoostingClassifier). Notebook tugas sebelumnya menggunakan LightGBM. Memilih HGB agar nama model sesuai, menghapus dependensi LightGBM, dan backend hanya memerlukan scikit-learn (sesuai `import sklearn` dalam tugas). Notebook telah diubah dan dijalankan ulang dari awal agar model utama adalah HGB dalam satu pipeline preprocessing + model yang sama. LightGBM dihapus dari `requirements.txt`.

## D2. Format input ("sum of features")

**Keputusan:** Body request adalah objek JSON dengan satu kunci per fitur, menggunakan nama kolom yang persis sama dengan data pelatihan (mis. `income`, `customer_age`, `payment_type`). Tidak digunakan vektor numerik datar, karena pipeline perlu nama kolom untuk memilah dan meng-encode fitur dengan benar. Satu baris per request.

## D3. Kolom wajib atau opsional (2.1.2.1)

**Keputusan:** Semua 30 fitur yang digunakan saat pelatihan adalah WAJIB (required). Tidak ada kolom opsional dengan default, karena tidak ada fitur dengan kode missing yang "sah" sebagai default bawaan — nilai `-1` (numerik) dan `null` (kategorik) ditangani oleh imputer di dalam pipeline, tetapi API menuntut kehadiran semua kolom agar prediksi deterministik dan lengkap.

Tabel fitur:

| # | Field | Tipe | Wajib | Default jika opsional | Keterangan |
|---|-------|------|-------|-----------------------|------------|
| 1 | income | float | Ya | - | |
| 2 | name_email_similarity | float | Ya | - | |
| 3 | prev_address_months_count | float | Ya | - | -1 = missing |
| 4 | current_address_months_count | float | Ya | - | -1 = missing |
| 5 | customer_age | int | Ya | - | |
| 6 | days_since_request | float | Ya | - | |
| 7 | intended_balcon_amount | float | Ya | - | |
| 8 | payment_type | str | Ya | - | {AA,AB,AC,AD,AE} |
| 9 | zip_count_4w | float | Ya | - | |
| 10 | velocity_6h | float | Ya | - | |
| 11 | velocity_24h | float | Ya | - | |
| 12 | velocity_4w | float | Ya | - | |
| 13 | bank_branch_count_8w | float | Ya | - | |
| 14 | date_of_birth_distinct_emails_4w | float | Ya | - | |
| 15 | employment_status | str | Ya | - | {CA..CG} |
| 16 | credit_risk_score | float | Ya | - | -1 = missing |
| 17 | email_is_free | int | Ya | - | {0,1} |
| 18 | housing_status | str | Ya | - | {BA..BG} |
| 19 | phone_home_valid | int | Ya | - | {0,1} |
| 20 | phone_mobile_valid | int | Ya | - | {0,1} |
| 21 | bank_months_count | float | Ya | - | -1 = missing |
| 22 | has_other_cards | int | Ya | - | {0,1} |
| 23 | proposed_credit_limit | float | Ya | - | |
| 24 | foreign_request | int | Ya | - | {0,1} |
| 25 | source | str | Ya | - | {INTERNET,TELEAPP} |
| 26 | session_length_in_minutes | float | Ya | - | -1 = missing |
| 27 | device_os | str | Ya | - | {linux,macintosh,other,windows,x11} |
| 28 | keep_alive_session | int | Ya | - | {0,1} |
| 29 | device_distinct_emails_8w | float | Ya | - | -1 = missing |
| 30 | device_fraud_count | int | Ya | - | |

Kolom kategorik menggunakan `Literal[...]` (nilai yang diketahui dari data). Kolom numerik yang menggunakan kode `-1` sebagai missing ditangani oleh imputer pipeline.

## D4. Response fields (2.1.3)

**Keputusan:** Persis lima kolom, tanpa tambahan, dalam satu model Pydantic `PredictResponse` agar mudah diubah jika instruktur meminta:

- `model_name` (string, `"fraud-hgb"`, dari config)
- `model_version` (string, dari `models/model_version.txt`, awalan SHA-256 12 karakter dari berkas joblib)
- `fraud_score` (float, hasil `predict_proba` kelas fraud)
- `is_fraud` (bool, `fraud_score >= threshold`)
- `threshold` (float, dari `models/threshold.json`)

Aturan `is_fraud` menggunakan `>=` (bukan `>`), konsisten dengan tugas.

## D5. Framework

**Keputusan:** FastAPI dengan Pydantic, dijalankan oleh uvicorn. Menghasilkan Swagger UI di `/docs` dan OpenAPI JSON di `/openapi.json` secara otomatis (memenuhi dokumentasi API). Endpoint `POST /predict` dilindungi API key statis melalui header `x-api-key`. `GET /health` dipublikasikan tanpa API key hanya untuk memuat model (opsional, dalam cakupan tugas).
