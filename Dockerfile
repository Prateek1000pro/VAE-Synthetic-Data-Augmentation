# Production-oriented container image for VAE LAB (read-only deployment defaults).
# NOTE: Gitignored research artifacts (outputs/ ~113.74 MB) are NOT baked into this image.
# Mount outputs/ read-only (or hydrate via scripts/cli.py hydrate --source-dir <mount>).

FROM python:3.11.9-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VAE_LAB_ENV=production \
    ENABLE_TRAINING=false \
    LOG_LEVEL=INFO \
    KERAS_HOME=/home/vaelab/.cache/keras \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

# Create dedicated non-root runtime user
RUN groupadd --gid 10001 vaelab \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin vaelab

# Install pinned dependencies first for better layer caching
COPY requirements-pinned.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements-pinned.txt

# Copy runtime source code only (no outputs/, runs/, notebooks/, tests/, or .git/)
COPY src/ ./src/
COPY app/ ./app/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
COPY config.py ./
COPY models/ ./models/
COPY registry/ ./registry/
COPY .streamlit/ ./.streamlit/

RUN pip install --no-cache-dir -e . --no-deps \
    && mkdir -p /app/outputs /app/runs /home/vaelab/.cache/keras \
    && chown -R vaelab:vaelab /app/runs /home/vaelab/.cache/keras

USER vaelab

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4); assert r.status == 200"

CMD ["streamlit", "run", "app/Home.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
