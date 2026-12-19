# Isolated CAIDA BGPStream (libbgpstream + pybgpstream) runtime for MRT ingestion
# Keeps the host OS clean without installing global C libraries.
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    autoconf \
    automake \
    build-essential \
    ca-certificates \
    curl \
    git \
    libbz2-dev \
    libcurl4-openssl-dev \
    liblzma-dev \
    libssl-dev \
    libtool \
    pkg-config \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Build wandio >= 4.2.0 (required by libbgpstream 2.2.0; Debian Bookworm ships 4.0)
ARG WANDIO_VERSION=4.2.4-1
RUN curl -fsSL "https://github.com/LibtraceTeam/wandio/archive/refs/tags/${WANDIO_VERSION}.tar.gz" -o /tmp/wandio.tar.gz \
    && tar -xzf /tmp/wandio.tar.gz -C /tmp \
    && cd "/tmp/wandio-${WANDIO_VERSION}" \
    && ./bootstrap.sh \
    && ./configure --prefix=/usr/local \
    && make -j"$(nproc)" \
    && make install \
    && ldconfig \
    && rm -rf /tmp/wandio.tar.gz "/tmp/wandio-${WANDIO_VERSION}"

# Build and install CAIDA libbgpstream from official release tarball (pre-generated configure).
# Note: glibc >= 2.34 removed deprecated pthread_yield() in favor of POSIX sched_yield().
# Only patch configure and C sources (never configure.ac) so autotools does not regenerate aclocal.m4.
ARG LIBBGPSTREAM_VERSION=2.2.0
RUN curl -fsSL "https://github.com/CAIDA/libbgpstream/releases/download/v${LIBBGPSTREAM_VERSION}/libbgpstream-${LIBBGPSTREAM_VERSION}.tar.gz" -o /tmp/libbgpstream.tar.gz \
    && tar -xzf /tmp/libbgpstream.tar.gz -C /tmp \
    && cd "/tmp/libbgpstream-${LIBBGPSTREAM_VERSION}" \
    && sed -i 's/pthread_yield/sched_yield/g' configure \
    && find . -type f \( -name '*.c' -o -name '*.h' \) -exec sed -i 's/pthread_yield/sched_yield/g' {} + \
    && ./configure --prefix=/usr/local --without-kafka \
    && make -j"$(nproc)" \
    && make install \
    && ldconfig \
    && rm -rf /tmp/libbgpstream.tar.gz "/tmp/libbgpstream-${LIBBGPSTREAM_VERSION}"

WORKDIR /workspace
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -r /tmp/requirements.txt \
    && pip install --no-cache-dir pybgpstream==2.0.2 \
    && rm -f /tmp/requirements.txt

ENV PYTHONPATH=/workspace
ENV MPLCONFIGDIR=/tmp/matplotlib

CMD ["python", "-c", "import pybgpstream; print('pybgpstream ready:', pybgpstream.__file__)"]
