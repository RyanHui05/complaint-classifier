# Serves the production model (models/production.json) with FastAPI on port 8000, CPU only.
#   docker build -t complaint-router .
#   docker run -p 8000:8000 complaint-router
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-serve.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir -r requirements-serve.txt

COPY complaintml/ complaintml/
COPY serve/ serve/
COPY models/ models/

RUN useradd --create-home appuser && mkdir -p logs && chown appuser logs
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
