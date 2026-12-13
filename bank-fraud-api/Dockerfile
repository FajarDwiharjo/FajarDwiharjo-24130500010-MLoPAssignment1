# Dockerfile untuk Fraud Scoring API (FastAPI + uvicorn)
# Build di dalam folder bank-fraud-api/

FROM python:3.11-slim

WORKDIR /app

# Install dependency terlebih dahulu agar layer cache efisien
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code dan model
COPY app ./app
COPY models ./models
COPY docs ./docs

# Expose port FastAPI/uvicorn
EXPOSE 8000

# Jalankan server tanpa --reload (production)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
