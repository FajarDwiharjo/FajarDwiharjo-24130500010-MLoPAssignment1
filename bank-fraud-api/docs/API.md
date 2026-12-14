# Panduan API — Fraud Scoring API

Endpoint untuk memberi setiap pengajuan pembukaan rekanan online sebuah **skor fraud** (probabilitas aplikasi adalah penipuan).

## Base URL

```
http://localhost:8000
```

Dokumentasi interaktif (Swagger UI): `http://localhost:8000/docs`  
OpenAPI JSON: `http://localhost:8000/openapi.json`  
Koleksi Postman: `docs/postman_collection.json`

## Autentikasi

Semua request ke `POST /predict` memerlukan header:

```
x-api-key: <API_KEY>
```

Nilai `API_KEY` diambil dari variabel lingkungan `API_KEY` (berkas `.env`, tidak dikomit). Contoh di `.env.example`.

Request tanpa kunci atau dengan kunci salah → **401** `{"detail": "Invalid or missing API key"}`.

## Endpoint: POST /predict

Body: objek JSON dengan satu kunci per fitur (30 fitur), nama kolom sama persis dengan data pelatihan. Satu baris per request.

Field tambahan opsional: `metadata` (JSON bebas, mis. `{"parameter1": "0.1", "parameter2": "0.1"}`). Digunakan sebagai catatan klien saja, **tidak** dibaca atau dipakai oleh model untuk prediksi.

Query parameter opsional: `?explain=true`. Jika dikirim, response akan menyertakan kolom tambahan `top_features` berisi 8 fitur paling berpengaruh dengan `confidence` score (rentang 0-1; fitur teratas = 1.00). Default tanpa parameter ini tetap mengembalikan tepat lima kolom.

### Contoh request

```http
POST /predict
Content-Type: application/json
x-api-key: dev-secret-key
```

```json
{
  "income": 0.2,
  "name_email_similarity": 0.728,
  "prev_address_months_count": 21,
  "current_address_months_count": 6,
  "customer_age": 30,
  "days_since_request": 0.027,
  "intended_balcon_amount": 37.45,
  "payment_type": "AA",
  "zip_count_4w": 1119,
  "velocity_6h": 7478.32,
  "velocity_24h": 6676.73,
  "velocity_4w": 4946.44,
  "bank_branch_count_8w": 1362,
  "date_of_birth_distinct_emails_4w": 10,
  "employment_status": "CA",
  "credit_risk_score": 203,
  "email_is_free": 0,
  "housing_status": "BC",
  "phone_home_valid": 0,
  "phone_mobile_valid": 1,
  "bank_months_count": 1,
  "has_other_cards": 0,
  "proposed_credit_limit": 200.0,
  "foreign_request": 0,
  "source": "INTERNET",
  "session_length_in_minutes": 6.19,
  "device_os": "other",
  "keep_alive_session": 1,
  "device_distinct_emails_8w": 1,
  "device_fraud_count": 0
}
```

Berkas lengkap: `docs/sample_request.json` (dapat diimpor ke Postman).

### Contoh response (200)

```json
{
  "model_name": "fraud-hgb",
  "model_version": "90eccddc4392",
  "fraud_score": 0.0009086077562054792,
  "is_fraud": false,
  "threshold": 0.051341762270918676
}
```

### Kolom response

| Kolom | Tipe | Keterangan |
|-------|------|------------|
| `model_name` | string | `"fraud-hgb"` |
| `model_version` | string | Awalan SHA-256 (12 karakter) berkas `models/fraud_model.joblib` |
| `fraud_score` | float | Probabilitas penipuan (`predict_proba` kelas 1), antara 0 dan 1 |
| `is_fraud` | bool | `true` bila `fraud_score >= threshold` |
| `threshold` | float | Ambang batas dari `models/threshold.json` |

### Kode kesalahan

| Status | Arti |
|--------|------|
| 200 | Sukses, mengembalikan lima kolom di atas. |
| 401 | `x-api-key` hilang atau salah. |
| 422 | Field wajib hilang atau tipe salah (format bawaan FastAPI). |
| 500 | Gagal prediksi (dilogkan di server; respons tidak menyebabkan jalur berkas/stack trace). |

## Endpoint publik: GET /health

Tanpa API key. Mengembalikan `{"status": "ok", "model_version": "..."}` untuk memastikan model sudah dimuat saat startup.

## Menjalankan

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # isi API_KEY
uvicorn app.main:app --reload
```

Lalu buka `http://localhost:8000/docs`.

## Catatan

- Model dimuat sekali saat startup (tidak tiap request).
- Aplikasi menolak mulai jika `API_KEY` atau berkas model hilang.
- Tidak ada database, antrian, cache, atau antarmuka pengguna (di luar cakupan tugas).
