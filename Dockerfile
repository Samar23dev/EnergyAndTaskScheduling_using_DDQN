# ── Base image ────────────────────────────────────────────────────────────
# Use TensorFlow GPU image for CUDA support
# Switch to tensorflow/tensorflow:2.13.0 for CPU-only
FROM tensorflow/tensorflow:2.13.0-gpu

# ── Metadata ──────────────────────────────────────────────────────────────
LABEL maintainer="Samar Mittal"
LABEL description="TaskSchedulingDQN - Energy-Aware Cloud Scheduling with Double DQN"
LABEL version="1.0"

# ── System dependencies ───────────────────────────────────────────────────
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────
# Copy requirements first for Docker layer caching
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Copy project files ────────────────────────────────────────────────────
COPY scheduler/   ./scheduler/
COPY models/      ./models/
COPY analysis/    ./analysis/
COPY utils/       ./utils/
COPY main.py      .
COPY dashboard.py .

# ── Create results directory ──────────────────────────────────────────────
RUN mkdir -p results

# ── Expose Streamlit port ─────────────────────────────────────────────────
EXPOSE 8501

# ── Default command: run experiment ──────────────────────────────────────
# Override with: docker run ... python main.py 50 --tasks 100 500
CMD ["python", "main.py", "50"]
