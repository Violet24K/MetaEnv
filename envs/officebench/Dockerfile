# OfficeBench task container. Upstream docker/Dockerfile with three changes:
#   - ubuntu is pinned to 22.04 (pip in ubuntu:latest refuses system installs);
#   - no API key is copied into the image (the `llm` app is answered on the host by the runner);
#   - the Python packages are installed from image-requirements.lock.txt (upstream pins only openai).
# Build context (assembled by scripts/setup/officebench.sh): this file's directory plus upstream's
# docker/docker.gitignore.
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y psmisc bsdmainutils cron bash sudo python3 python3-pip imagemagick dnsutils git tree \
        net-tools iputils-ping coreutils curl cpio jq vim libreoffice tesseract-ocr libtesseract-dev && \
    apt-get clean && rm -rf /var/lib/apt/lists/*
COPY ./image-requirements.lock.txt /requirements.txt
RUN python3 -m pip install --upgrade pip && python3 -m pip install -r /requirements.txt && rm /requirements.txt
RUN echo placeholder > /openai_key.txt
COPY ./docker.gitignore /.gitignore
RUN git config --global user.email "office_agent_bench@universityofcalifornia.edu" && \
    git config --global user.name "office_agent_bench@universityofcalifornia.edu" && \
    git init && git add -A && git commit -q -m 'initial commit'
WORKDIR /
