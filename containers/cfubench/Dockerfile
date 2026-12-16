# syntax=docker/dockerfile:1
FROM ubuntu@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18

ARG DEBIAN_FRONTEND=noninteractive
ARG PLATFORM_MANIFEST_DIGEST=unknown

LABEL org.opencontainers.image.title="cfubench solver toolchain" \
      org.opencontainers.image.description="Public CfuGym/Embench platform, RISC-V toolchain and offline self-test helpers; no Vivado or private verifier" \
      cfubench.platform.manifest_digest="$PLATFORM_MANIFEST_DIGEST" \
      cfubench.image.schema="cfubench/1"

RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-21-jdk-headless \
    verilator=5.020-1 \
    yosys=0.33-5build2 \
    gcc-riscv64-unknown-elf=13.2.0-11ubuntu1+12 \
    binutils-riscv64-unknown-elf=2.42-1ubuntu1+6 \
    picolibc-riscv64-unknown-elf=1.8.6-2 \
    make \
    g++ \
    python3 \
    python3-pip \
    python3-yaml \
    ca-certificates \
    curl \
    perl \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://github.com/sbt/sbt/releases/download/v1.10.0/sbt-1.10.0.tgz \
    | tar -xz -C /opt && ln -s /opt/sbt/bin/sbt /usr/local/bin/sbt

RUN python3 -m pip install --no-cache-dir --break-system-packages \
      amaranth==0.5.10 amaranth-yosys==0.71.0.0.post135

RUN mkdir -p /opt/toolchains/bin /opt/toolchains/cache /opt/cfubench /platform \
             /work /scratch /home/agent /run/cfubench /config /tmp \
 && for tool in java sbt python3 make yosys riscv64-unknown-elf-gcc verilator gcc g++ cc; do \
      case "$tool" in \
        java) target=/usr/bin/java ;; \
        sbt) target=/opt/sbt/bin/sbt ;; \
        python3) target=/usr/bin/python3 ;; \
        make) target=/usr/bin/make ;; \
        yosys) target=/usr/bin/yosys ;; \
        riscv64-unknown-elf-gcc) target=/usr/bin/riscv64-unknown-elf-gcc ;; \
        verilator) target=/usr/bin/verilator ;; \
        gcc) target=/usr/bin/gcc ;; \
        g++) target=/usr/bin/g++ ;; \
        cc) target=/usr/bin/cc ;; \
      esac; \
      printf '#!/bin/sh\nexec %s "$@"\n' "$target" > "/opt/toolchains/bin/$tool"; \
      chmod 0755 "/opt/toolchains/bin/$tool"; \
    done \
 && touch /opt/opencode /config/opencode.json /run/cfubench/control.sock

ENV HOME=/home/agent \
    PATH=/opt/toolchains/bin:/opt/cfubench:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    SBT_OPTS="-Dsbt.boot.directory=/home/agent/.sbt/boot -Dsbt.ivy.home=/home/agent/.ivy2" \
    COURSIER_CACHE=/home/agent/.cache/coursier \
    LANG=C.UTF-8 \
    OPENCODE_DISABLE_AUTOUPDATE=true \
    OPENCODE_DISABLE_MODELS_FETCH=true

COPY platform/repo /platform/repo
COPY client/bench /opt/cfubench/bench
COPY client/selftest /opt/cfubench/selftest
COPY client/entrypoint /opt/cfubench/entrypoint
RUN chmod 0755 /opt/cfubench/bench /opt/cfubench/selftest /opt/cfubench/entrypoint \
 && chmod 0777 /home/agent /scratch

# Prewarm the sbt/Coursier/Ivy caches under /opt/toolchains/cache. The
# temporary platform copy is removed; the source snapshot stays under
# /platform/repo and the image copies are never used for writable builds.
RUN mkdir -p /opt/toolchains/cache/sbt/boot /opt/toolchains/cache/coursier /opt/toolchains/cache/ivy2 \
 && cp -a /platform/repo /tmp/prewarm \
 && cd /tmp/prewarm \
 && SBT_OPTS="-Dsbt.boot.directory=/opt/toolchains/cache/sbt/boot -Dsbt.ivy.home=/opt/toolchains/cache/ivy2" \
    COURSIER_CACHE=/opt/toolchains/cache/coursier \
    sbt -batch compile \
 && cd / && rm -rf /tmp/prewarm \
 && chmod -R a-w /opt/toolchains/cache

ENTRYPOINT ["/opt/cfubench/entrypoint"]
