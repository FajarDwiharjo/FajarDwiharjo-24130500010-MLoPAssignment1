# Fraud Scoring API

Backend layanan dengan satu endpoint `POST /predict` yang mengembalikan skor fraud untuk satu pengajuan pembukaan rekening online. Model diekspor dari notebook tugas sebelumnya sebagai `models/fraud_model.joblib` (pipeline lengkap: preprocessing + `HistGradientBoostingClassifier`, nama model `"fraud-hgb"`).

## Struktur proyek

```
bank-fraud-api/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app, /predict, /health, lifespan
│   ├── config.py        # env: API_KEY, MODEL_PATH, THRESHOLD_PATH, VERSION_PATH, MODEL_NAME
│   ├── security.py      # pengecekan header x-api-key (secrets.compare_digest)
│   ├── schemas.py       # PredictRequest / PredictResponse (Pydantic)
│   └── model_loader.py  # memuat joblib, threshold, versi sekali saat startup
├── models/
│   ├── fraud_model.joblib
│   ├── threshold.json
│   └── model_version.txt
├── tests/
│   └── test_predict.py
├── docs/
│   ├── postman_collection.json
│   ├── openapi.json
│   ├── sample_request.json
│   └── API.md
├── DECISIONS.md         # (lihat juga root DECISIONS.md: D1-D5)
├── requirements.txt
├── .env.example         # template, tanpa rahasia nyata
└── .gitignore
```

`DECISIONS.md` lengkap (keputusan D1-D5) berada di root repositori.

## 1. Install

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Windows (Git bash):   source .venv/Scripts/activate
# Linux/Mac:            source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` mencakup (terpinta): `fastapi`, `uvicorn`, `pydantic`, `scikit-learn==1.9.1` (sama dengan versi saat ekspor model), `joblib`, `pandas`, `numpy`, `pytest`, `httpx`.

## 2. Konfigurasi

```bash
cp .env.example .env
```

Isi `API_KEY` di `.env` (contoh `API_KEY=dev-secret-key`). Kunci dibaca dari variabel lingkungan `API_KEY`; tidak pernah dikodekan secara langsung atau dikomit.

| Variabel | Contoh | Tujuan |
|----------|--------|--------|
| `API_KEY` | `dev-secret-key` | wajib, dicek di header `x-api-key` |
| `MODEL_PATH` | `models/fraud_model.joblib` | berkas joblib |
| `THRESHOLD_PATH` | `models/threshold.json` | ambang batas |
| `VERSION_PATH` | `models/model_version.txt` | versi model |
| `MODEL_NAME` | `fraud-hgb` | nilai `model_name` |

## 3. Jalankan

```bash
uvicorn app.main:app --reload
```

Server berjalan di `http://localhost:8000`.

## 4. Uji

```bash
pytest -q
```

Hasil yang diharapkan: 8 tests lulus (200 dengan kunci valid, 401 kunci hilang/salah, 422 field hilang, `is_fraud == score >= threshold`, `threshold` sama dengan `threshold.json`, skor antara 0 dan 1, deterministik).

## 5. Dokumentasi

- Swagger UI: `http://localhost:8000/docs` (tampilkan `/predict`, body request, skema response, header `x-api-key`)
- OpenAPI JSON: `http://localhost:8000/openapi.json` (disimpan di `docs/openapi.json`)
- Koleksi Postman: `docs/postman_collection.json` (contoh request valid 200 dan kunci salah 401)
- Panduan: `docs/API.md`

Contoh pemanggilan:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "x-api-key: $API_KEY" \
  -d @docs/sample_request.json
```

## Respons

Persis lima kolom:

```json
{
  "model_name": "fraud-hgb",
  "model_version": "90eccddc4392",
  "fraud_score": 0.074,
  "is_fraud": false,
  "threshold": 0.0513
}
```

## Keamanan

- `API_KEY` dibaca dari env; `.env` ada di `.gitignore` dan tidak dikomit.
- Kunci dibandingkan dengan `secrets.compare_digest`.
- `/docs` dan `/openapi.json` publik; `/predict` membutuhkan kunci.
- Respons tidak pernah mencakup traceback atau jalur berkas server.
