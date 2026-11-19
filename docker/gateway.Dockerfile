FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ADAPTOS_CONFIG_DIR=/app/configs

WORKDIR /app

# Install dependencies first so code edits don't invalidate this layer.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY configs ./configs

RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"

CMD ["uvicorn", "adaptos.serving.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
