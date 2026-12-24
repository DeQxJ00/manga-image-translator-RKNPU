ARG PIP_NO_INDEX=0
FROM python:3.11-slim-bookworm AS deps-0
RUN apt-get update && apt-get install -y --no-install-recommends g++ && \
    pip wheel --no-deps -w /compiled PyHyphen==4.0.4 \
    https://github.com/zyddnys/pydensecrf/archive/3ca3d8f0cbd9701f4a765f97fbad43f9b2fe80a6.zip

FROM python:3.11-slim-bookworm AS deps-1
RUN mkdir /compiled

FROM deps-${PIP_NO_INDEX} AS selected
FROM python:3.11-slim-bookworm
WORKDIR /app
COPY docker/rknpu/requirements.txt /tmp/rknpu.txt
ARG PIP_NO_INDEX=0
RUN --mount=type=bind,source=docker/rknpu/wheels,target=/wheels --mount=type=bind,from=selected,source=/compiled,target=/compiled \
    pip install --no-cache-dir --disable-pip-version-check --find-links=/compiled --find-links=/wheels -r /tmp/rknpu.txt && pip check
COPY server /app/server
COPY fonts /app/fonts
COPY manga_translator /app/manga_translator
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 \
    MANGA_RKNPU=1 MANGA_RKNPU_WORKER=1 RKNN_LIB=/app/models/librknnrt.so
ENTRYPOINT ["python", "-u", "-m", "manga_translator.rknpu"]
