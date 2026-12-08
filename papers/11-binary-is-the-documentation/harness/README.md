# Paper 11 Harness — *The Binary Is the Documentation*

Containerized, zero-internet, OpenCode + OpenRouter evaluation harness for measuring self-guided LLM discovery of Faber using only the immutable `faber` release binary.

## Architecture

- **`controller/`** — Single private Fly Machine (no public HTTP service, backed by a Fly Volume) on Fly's private `6PN` network. It is the **only** component that holds `OPENROUTER_API_KEY`. It proxies OpenRouter `/v1/*` requests (both streaming SSE and JSON), enforces per-trial and global USD spend caps, logs exact OpenRouter token/cost telemetry, and collects finished trial bundles.
- **`trial/`** — Ephemeral (`auto_destroy: true`) `x86_64` Firecracker microVMs built from `trial/Dockerfile` containing:
  - SHA-256-verified immutable `faber-v1.33.0-x86_64-unknown-linux-gnu`
  - Read-only ablation shim (`full`, `no-help-banner`, `no-skills`, `diagnostics-only`)
  - Pinned `opencode 1.18.21` (`--pure`, web/MCP/external-directory tools disabled)
  - Kernel egress firewall (`iptables` + `ip6tables`) blocking all outbound IPv4/IPv6 except loopback and the private controller proxy
  - Hidden `root`-only black-box verifiers (`scenarios/*/verify.py`) executed only after `opencode` exits
- **`orchestrate.py`** — Wave driver that iterates one scenario at a time, launches one Fly Machine per `(model, provider)` entry in parallel, waits for the wave barrier, pulls collected bundles over `fly proxy`, and generates `REPORT.md`.
- **`analyze.py`** — Parses OpenCode JSON events, proxy token/cost telemetry, egress proofs, and verifier results into structured metrics and Markdown scoreboards.

## Quick Start (Pilot Wave)

1. Create the two Fly apps once (in the same org, e.g., `personal`):
   ```bash
   fly apps create faber-p11-controller --org personal
   fly apps create faber-p11-trial --org personal
   fly volumes create p11_data --app faber-p11-controller --region iad --size 10
   ```
2. Set secrets on the controller app (never committed to Git):
   ```bash
   fly secrets set \
     OPENROUTER_API_KEY="sk-or-..." \
     ADMIN_TOKEN="$(openssl rand -hex 24)" \
     --app faber-p11-controller
   ```
3. Deploy the controller and push the trial image:
   ```bash
   cd controller && fly deploy --app faber-p11-controller
   cd ../trial && fly deploy --app faber-p11-trial --build-only --push
   ```
4. Run the 1-scenario × 4-model pilot wave:
   ```bash
   python3 orchestrate.py \
     --controller-app faber-p11-controller \
     --trial-app faber-p11-trial \
     --roster rosters/pilot-4.json \
     --scenarios 00-cold-start \
     --arm full \
     --replicates 1 \
     --max-trial-usd 1.50 \
     --max-run-usd 5.00
   ```
