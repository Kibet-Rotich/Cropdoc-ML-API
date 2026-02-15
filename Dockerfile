# ─── Stage 1: Build environment ───────────────────────────────────────
FROM python:3.10-slim AS build

WORKDIR /app

# Install system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libjpeg-dev \
    zlib1g-dev \
    libpng-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ─── Stage 2: Runtime environment ─────────────────────────────────────
FROM python:3.10-slim

# Set up a new user named "user" with user ID 1000
RUN useradd -m -u 1000 user

WORKDIR /app

# Copy installed packages from build stage
COPY --from=build /usr/local/lib/python3.10 /usr/local/lib/python3.10
COPY --from=build /usr/local/bin /usr/local/bin

# Copy application code
COPY --chown=user:user . .

# Create the media directory and set permissions so the app can write to it
RUN mkdir -p /app/media/uploads /app/media/lime_explanations && \
    chown -R user:user /app/media

# Switch to the non-root user
USER user

# Set home to the user's home directory
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1

# Expose the specific Hugging Face port
EXPOSE 7860

# Command updated to port 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]