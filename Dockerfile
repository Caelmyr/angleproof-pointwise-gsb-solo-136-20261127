FROM python:3.11-slim
ARG PIP_INDEX=
WORKDIR /app
COPY requirements.txt ./
RUN if [ -n "$PIP_INDEX" ]; then python -m pip install --only-binary=:all: --no-cache-dir --index-url "$PIP_INDEX" -r requirements.txt; else python -m pip install --only-binary=:all: --no-cache-dir -r requirements.txt; fi
COPY . .
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 BIND_ADDRESS=0.0.0.0 ANGLEPROOF_DATA=/data OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
EXPOSE 8080
CMD ["./start.sh"]
