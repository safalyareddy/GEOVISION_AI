FROM python:3.10-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    HOME=/home/appuser \
    PORT=7860

WORKDIR /app

# Install native dependencies required for OpenCV and image processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged user (UID 1000 required for Hugging Face Spaces)
RUN useradd -m -u 1000 appuser && \
    mkdir -p /home/appuser/.cache && \
    chown -R appuser:appuser /app /home/appuser

# Production runtime dependencies only (ONNX Runtime; no PyTorch)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy ONLY the production application (no research code, checkpoints, datasets or PyTorch tooling).
# Serving artifacts are resolved at runtime from the pinned Hugging Face revision in src/serving_artifacts.json,
# or from a mounted directory via GEOVISION_ARTIFACT_DIR; both are SHA-256 verified before use.
COPY --chown=appuser:appuser app.py ./
COPY --chown=appuser:appuser .streamlit/ .streamlit/
COPY --chown=appuser:appuser assets/demo/ assets/demo/
COPY --chown=appuser:appuser docker/entrypoint.sh docker/entrypoint.sh
COPY --chown=appuser:appuser src/__init__.py src/serving.py src/serving_artifacts.json src/
COPY --chown=appuser:appuser src/utils/__init__.py src/utils/artifacts.py src/utils/domain_screener.py \
     src/utils/geotiff.py src/utils/image_decoding.py src/utils/input_validator.py src/utils/
COPY --chown=appuser:appuser src/utils/assets/ src/utils/assets/

# Ensure entrypoint is executable
RUN chmod +x docker/entrypoint.sh

# Expose Streamlit dashboard port
EXPOSE 7860

# Switch to non-root execution
USER appuser

# Healthcheck against Streamlit health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://127.0.0.1:7860/_stcore/health || exit 1

# Launch Streamlit dashboard directly via entrypoint
CMD ["bash", "docker/entrypoint.sh"]
