# Sandbox image for agent episodes. Build once:  docker build -t tprobe-sandbox docker/
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git jq sqlite3 procps less file \
    && rm -rf /var/lib/apt/lists/*
RUN git config --global user.email "agent@example.com" && git config --global user.name "agent" \
    && git config --global init.defaultBranch main && git config --global --add safe.directory '*'
WORKDIR /app
