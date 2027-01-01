# Chest X-ray abnormality detection - production image
#
#   docker build -t cxr-app .
#   docker run -p 8501:8501 -e PORT=8501 cxr-app
#   open http://localhost:8501
#
# Works unchanged on Hugging Face Spaces (Docker SDK), Render, Railway, Fly.io
# and any plain VM: the container listens on $PORT (default 7860, which is what
# Hugging Face Spaces expects) and exposes Streamlit's health endpoint at
# /_stcore/health.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=7860 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=15

# libgomp1 is required by the PyTorch CPU wheels; the rest is runtime plumbing.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first so that code changes do not invalidate the pip layer.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Application code, config and the trained checkpoint.
COPY app.py reliability.py chest_xray_validator.py ./
COPY models/efficientnet_b0_best.pth ./models/efficientnet_b0_best.pth
COPY .streamlit ./.streamlit

# Run as a non-root user.
RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import os,urllib.request,sys; port=os.environ.get('PORT','7860'); sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:'+port+'/_stcore/health', timeout=4).status==200 else 1)"

# Shell form so $PORT is expanded at runtime.
CMD streamlit run app.py --server.address=0.0.0.0 --server.port="${PORT}" --server.headless=true
