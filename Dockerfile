# Сборка:  docker buildx build --platform linux/arm64 -t chatty-cv-solution:latest --load .
# Сдача:   docker save chatty-cv-solution:latest | gzip > solution.tar.gz
FROM --platform=linux/arm64 python:3.11-slim
RUN pip install --no-cache-dir numpy onnxruntime opencv-python-headless
COPY solution /solution
RUN chmod +x /solution/run
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
