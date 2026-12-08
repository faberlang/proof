FROM --platform=linux/amd64 debian:bookworm-slim

ARG FABER_VERSION=1.33.0
ARG FABER_SHA256=0cf85f787f305f29cae47db99f79059da0690cbf27f0dd7f95775f16b66fcb7f
ARG OPENCODE_VERSION=1.18.21

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    FABER_RELEASE="faber-v${FABER_VERSION}" \
    FABER_TARBALL_SHA256="${FABER_SHA256}" \
    CONTAINER_ARCH="x86_64-unknown-linux-gnu"

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      tar \
      gzip \
      python3 \
      gcc \
      libc6-dev \
      iproute2 \
      git \
      ripgrep \
    && rm -rf /var/lib/apt/lists/*

# Dedicated group for execute-only setgid ablation wrapper (blocks strings/cat/direct-exec)
RUN groupadd -r faberexec

# Install SHA-256-verified immutable Faber release binary inside root:faberexec 0710 dir
RUN mkdir -p /opt/faber/bin-real /opt/faber/bin /tmp/faber-dl \
    && curl -fsSL \
         "https://github.com/faberlang/releases/releases/download/faber-v${FABER_VERSION}/faber-v${FABER_VERSION}-x86_64-unknown-linux-gnu.tar.gz" \
         -o /tmp/faber-dl/faber.tar.gz \
    && echo "${FABER_SHA256}  /tmp/faber-dl/faber.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/faber-dl/faber.tar.gz -C /tmp/faber-dl \
    && FABER_FOUND="$(find /tmp/faber-dl -type f -name faber -perm /111 | head -n 1)" \
    && test -n "${FABER_FOUND}" \
    && install -m 0511 -o root -g faberexec "${FABER_FOUND}" /opt/faber/bin-real/faber \
    && chown root:faberexec /opt/faber/bin-real \
    && chmod 0710 /opt/faber/bin-real \
    && rm -rf /tmp/faber-dl \
    && /opt/faber/bin-real/faber --version

# Install pinned OpenCode Linux x64 binary
RUN mkdir -p /tmp/oc-dl \
    && curl -fsSL \
         "https://github.com/anomalyco/opencode/releases/download/v${OPENCODE_VERSION}/opencode-linux-x64.tar.gz" \
         -o /tmp/oc-dl/opencode.tar.gz \
    && tar -xzf /tmp/oc-dl/opencode.tar.gz -C /tmp/oc-dl \
    && OC_FOUND="$(find /tmp/oc-dl -type f -name opencode -perm /111 | head -n 1)" \
    && test -n "${OC_FOUND}" \
    && install -m 0755 -o root -g root "${OC_FOUND}" /usr/local/bin/opencode \
    && rm -rf /tmp/oc-dl \
    && /usr/local/bin/opencode --version

# Unprivileged trial user + workspace
RUN useradd -m -u 1000 -s /bin/bash trial \
    && mkdir -p /workspace /tmp/trial-out \
    && chown trial:trial /workspace

# Compile execute-only setgid C ablation wrapper and delete its source from the image
COPY trial/faber-shim.c /tmp/faber-shim.c
RUN gcc -O2 -Wall -Wextra -Werror /tmp/faber-shim.c -o /opt/faber/bin/faber \
    && rm -f /tmp/faber-shim.c \
    && chown root:faberexec /opt/faber/bin/faber \
    && chmod 2111 /opt/faber/bin/faber

# Install netns bridge, entrypoint, and hidden root-only scenarios/verifiers
COPY trial/netns-bridge.py /usr/local/bin/netns-bridge.py
COPY trial/entrypoint.sh /usr/local/bin/trial-entrypoint.sh
COPY scenarios /opt/harness/scenarios

RUN chmod 0755 /usr/local/bin/netns-bridge.py /usr/local/bin/trial-entrypoint.sh \
    && chown -R root:root /opt/harness \
    && chmod 0700 /opt/harness /opt/harness/scenarios

# Build-time self-test: verify trial user can run `faber` through shim but CANNOT read shim or bin-real
RUN su -s /bin/bash trial -c ' \
      /opt/faber/bin/faber --version \
      && ! cat /opt/faber/bin/faber >/dev/null 2>&1 \
      && ! ls /opt/faber/bin-real >/dev/null 2>&1 \
      && ! cat /opt/faber/bin-real/faber >/dev/null 2>&1 \
      && ! /opt/faber/bin-real/faber --version >/dev/null 2>&1 \
    '

ENV PATH="/opt/faber/bin:/usr/local/bin:/usr/bin:/bin"

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/trial-entrypoint.sh"]
