#!/usr/bin/env bash
set -e

# Port defaults to 7860 (Hugging Face Spaces and Cloud default)
PORT="${PORT:-7860}"

echo "=========================================================="
echo " Starting GeoVision AI Platform in Container Environment "
echo " Public UI Port:      ${PORT}"
echo " User UID/GID:        $(id -u):$(id -g)"
echo " Working Directory:   $(pwd)"
echo " Architecture:        Streamlit + ONNX Runtime (FPN, UNet++)"
echo "=========================================================="

# Ensure cache directories exist with appropriate permissions
mkdir -p /app/checkpoints "${HOME}/.cache/geovision/checkpoints" /tmp/geovision

# Pre-flight (report only; downloads and loads nothing): list the pinned serving artifacts.
# Models are downloaded, hash-verified and loaded lazily on first use.
python -c "
from src.utils.artifacts import manifest, LOCAL_DIR
m = manifest()
print('Serving artifacts', m['version'], '| hub revision:', (m['hub'].get('revision') or 'NOT PINNED'))
for k, v in m['artifacts'].items():
    print(f'  • {k:<16}: {v[\"file\"]} ({v[\"bytes\"]/1e6:.1f} MB) local={(LOCAL_DIR / v[\"file\"]).exists()}')
" || true

# Signal handling for graceful shutdown
cleanup() {
    echo "Received termination signal. Shutting down gracefully..."
    if [ -n "$STREAMLIT_PID" ] && kill -0 "$STREAMLIT_PID" 2>/dev/null; then
        echo "Stopping Streamlit (PID $STREAMLIT_PID)..."
        kill -TERM "$STREAMLIT_PID" 2>/dev/null || true
    fi
    wait "$STREAMLIT_PID" 2>/dev/null || true
    echo "GeoVision AI services stopped cleanly."
    exit 0
}

trap cleanup SIGTERM SIGINT SIGQUIT

# Start Streamlit dashboard on configured port
echo "Starting Streamlit dashboard on 0.0.0.0:${PORT}..."
streamlit run app.py \
    --server.port "${PORT}" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --browser.gatherUsageStats false &
STREAMLIT_PID=$!

# Wait on Streamlit process
wait "$STREAMLIT_PID"
cleanup
