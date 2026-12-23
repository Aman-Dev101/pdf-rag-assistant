FROM python:3.12-slim

# Hugging Face Spaces runs containers as user 1000, so we create that user up front
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface
RUN mkdir -p /home/user/app
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image far smaller than the default CUDA build
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

# Download the embedding model at build time so the container starts fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
ENV HF_HUB_OFFLINE=1

COPY --chown=user pyproject.toml .
COPY --chown=user src ./src
RUN pip install --user --no-deps .
RUN python -m rag.samples || echo "Sample index not built at build time; the app builds it on first start."
COPY --chown=user app.py .
COPY --chown=user .streamlit ./.streamlit

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
