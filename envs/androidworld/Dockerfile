# AndroidWorld runtime image: Python packages, a JRE for sdkmanager / avdmanager and the system libraries the
# Android emulator needs. The Android SDK, the AVD, the code and the outputs are bind-mounted from the host, and
# the container runs as the calling user (plus the group that owns /dev/kvm), so no file is root-owned.
#   docker build -t metaenv-androidworld:1.0 envs/androidworld
FROM python:3.11.18-slim-bookworm
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      libdrm2 libxkbcommon0 libgbm1 libasound2 libnss3 libxcursor1 libpulse0 libxshmfence1 \
      libdbus-glib-1-2 libx11-6 libxext6 libxrender1 libxi6 libxtst6 libxrandr2 libxcomposite1 libxdamage1 \
      libgl1 libegl1 libglib2.0-0 libxkbfile1 libsm6 libice6 rsync ffmpeg procps curl unzip git openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install --no-cache-dir --timeout 60 --retries 5 -r /tmp/requirements.lock.txt
