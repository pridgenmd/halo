FROM python:3.11.14-bookworm@sha256:7489d7e0542e9e5548fb1b0a8689ae7dfefc10bae31c21aa11f1046a2e5bc37f
RUN apt-get update && apt-get install --no-install-recommends -y libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/s960-requirements.txt
RUN python -m pip install --no-cache-dir numpy==2.4.6 setuptools==80.9.0 wheel && \
    python -m pip install --no-cache-dir -r /tmp/s960-requirements.txt && \
    python -c 'import pybullet as p, cv2; assert p.isNumpyEnabled()'
