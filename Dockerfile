# ─────────────────────────────────────────────────────────────────────────────
# GAN (Generative Autoregressive Network) Dockerfile
# Base: python:3.10-slim (Debian Bookworm, minimal footprint ~130 MB)
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.10-slim

# ── System dependencies ───────────────────────────────────────────────────────
# build-essential is needed by some torch wheels; cleaned up after install.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ───────────────────────────────────────────────────────
# Pin versions for reproducibility. Use the CPU-only torch index to keep the
# image size manageable (~800 MB vs ~4 GB for the CUDA variant).
# To enable GPU inside Docker, replace the --index-url with the cuda index and
# ensure your host has nvidia-docker2 installed.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# ── Non-root user (security best practice) ────────────────────────────────────
# Running as root inside a container is a security risk: an attacker who
# escapes the container would have root on the host.
RUN groupadd --gid 1001 gan \
 && useradd  --uid 1001 --gid gan --shell /bin/bash --create-home gan

# ── Application files ─────────────────────────────────────────────────────────
WORKDIR /app

COPY model.py    /app/model.py
COPY train.py    /app/train.py
COPY generate.py /app/generate.py

# Create the directories the volumes will be mounted into and ensure the
# non-root user owns them so it can write checkpoints and plots.
RUN mkdir -p /app/data /app/output \
 && chown -R gan:gan /app

USER gan

# Default command: start training.
CMD ["python", "train.py"]
