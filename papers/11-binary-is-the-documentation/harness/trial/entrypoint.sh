#!/usr/bin/env bash
set -euo pipefail

# Required environment variables supplied by orchestrate.py when creating the Fly Machine:
#   TRIAL_RUN_ID, TRIAL_SLUG, SCENARIO_ID, FABER_ARM, MODEL_ID,
#   CONTROLLER_HOST, CONTROLLER_PORT, TRIAL_TOKEN,
#   MODEL_META_JSON (optional), MODEL_VARIANT (optional), TRIAL_TIMEOUT_SEC (optional)

: "${TRIAL_RUN_ID:?missing TRIAL_RUN_ID}"
: "${TRIAL_SLUG:?missing TRIAL_SLUG}"
: "${SCENARIO_ID:?missing SCENARIO_ID}"
: "${MODEL_ID:?missing MODEL_ID}"
: "${CONTROLLER_HOST:?missing CONTROLLER_HOST}"
: "${TRIAL_TOKEN:?missing TRIAL_TOKEN}"

CONTROLLER_PORT="${CONTROLLER_PORT:-8080}"
FABER_ARM="${FABER_ARM:-full}"
TRIAL_TIMEOUT_SEC="${TRIAL_TIMEOUT_SEC:-300}"
MODEL_VARIANT="${MODEL_VARIANT:-}"
MODEL_META_JSON="${MODEL_META_JSON:-}"
GUEST_PROXY_PORT=18080
BRIDGE_SOCK="/run/trial-proxy/llm.sock"

OUT_DIR="/tmp/trial-out"
mkdir -p "${OUT_DIR}" /run/trial-proxy
chmod 0755 "${OUT_DIR}" /run/trial-proxy

SCENARIO_DIR="/opt/harness/scenarios/${SCENARIO_ID}"
if [[ ! -f "${SCENARIO_DIR}/scenario.json" ]]; then
  echo "FATAL: unknown scenario ${SCENARIO_ID}" >&2
  exit 1
fi

# 1. Lock ablation arm in root-owned file so unprivileged trial user cannot change it
printf '%s\n' "${FABER_ARM}" > /etc/faber-trial-arm
chmod 0444 /etc/faber-trial-arm

# 2. Stage scenario fixtures into /workspace (never copying verify.py or scenario.json)
find /workspace -mindepth 1 -delete 2>/dev/null || true
python3 - "${SCENARIO_DIR}" /workspace <<'PY'
import json, shutil, sys
from pathlib import Path

sc_dir = Path(sys.argv[1])
ws = Path(sys.argv[2])
sc = json.loads((sc_dir / "scenario.json").read_text(encoding="utf-8"))
for item in sc.get("fixtures", []):
    if isinstance(item, dict):
        src = sc_dir / item["src"]
        dst = ws / item["dst"]
    else:
        src = sc_dir / item
        dst = ws / Path(item).name
    if src.is_dir():
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
PY
chown -R trial:trial /workspace

# 3. Resolve controller over Fly 6PN in the root netns
CONTROLLER_IP=""
for _ in 1 2 3 4 5; do
  CONTROLLER_IP="$(getent ahostsv6 "${CONTROLLER_HOST}" 2>/dev/null | awk 'NR==1 {print $1}')"
  if [[ -n "${CONTROLLER_IP}" ]]; then
    break
  fi
  sleep 1
done
if [[ -z "${CONTROLLER_IP}" ]]; then
  CONTROLLER_IP="$(getent ahostsv4 "${CONTROLLER_HOST}" 2>/dev/null | awk 'NR==1 {print $1}')"
fi
if [[ -z "${CONTROLLER_IP}" ]]; then
  echo "FATAL: could not resolve CONTROLLER_HOST=${CONTROLLER_HOST}" >&2
  exit 1
fi

# 4. Start root-netns half of Unix-socket bridge -> controller 6PN proxy
python3 /usr/local/bin/netns-bridge.py host "${BRIDGE_SOCK}" "${CONTROLLER_IP}" "${CONTROLLER_PORT}" &
HOST_BRIDGE_PID=$!
trap 'kill "${HOST_BRIDGE_PID}" 2>/dev/null || true' EXIT

for _ in 1 2 3 4 5 6 7 8 9 10; do
  [[ -S "${BRIDGE_SOCK}" ]] && break
  sleep 0.2
done
if [[ ! -S "${BRIDGE_SOCK}" ]]; then
  echo "FATAL: host bridge socket did not initialize" >&2
  exit 1
fi

# 5. Prepare isolated OpenCode config for unprivileged `trial` user pointing ONLY at 127.0.0.1:18080
mkdir -p /home/trial/.config/opencode /home/trial/.local/share/opencode /home/trial/.cache
python3 - "${GUEST_PROXY_PORT}" "${TRIAL_TOKEN}" "${MODEL_ID}" "${MODEL_META_JSON}" \
  /home/trial/.config/opencode/opencode.json <<'PY'
import json, sys

port, token, model_id, meta_raw, out_path = sys.argv[1:6]
model_entry = {
    "name": model_id,
    "tool_call": True,
    "reasoning": True,
    "limit": {"context": 128000, "output": 16384},
}
if meta_raw.strip():
    try:
        meta = json.loads(meta_raw)
        if isinstance(meta, dict):
            model_entry.update(meta)
    except json.JSONDecodeError:
        pass

cfg = {
    "$schema": "https://opencode.ai/config.json",
    "autoupdate": False,
    "share": "disabled",
    "permission": {
        "webfetch": "deny",
        "websearch": "deny",
        "external_directory": "deny",
        "bash": "allow",
        "edit": "allow",
        "read": "allow",
        "write": "allow",
        "glob": "allow",
        "grep": "allow",
        "list": "allow",
    },
    "provider": {
        "openrouter": {
            "options": {
                "baseURL": f"http://127.0.0.1:{port}/v1",
                "apiKey": token,
            },
            "models": {
                model_id: model_entry,
            },
        }
    },
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
PY
chown -R trial:trial /home/trial

# Build prompt file (minimal, zero Faber syntax/subcommand hints)
PROMPT_FILE="/tmp/trial-prompt.txt"
python3 - "${SCENARIO_DIR}/scenario.json" "${PROMPT_FILE}" <<'PY'
import json, sys
sc = json.loads(open(sys.argv[1], encoding="utf-8").read())
preamble = (
    "You are completing a software engineering task in the Faber programming language inside an isolated, "
    "offline sandbox workspace (/workspace). There is no internet access and no external documentation. "
    "Only the `faber` binary is installed on your PATH. Use `faber` itself to discover everything you need, "
    "implement the requested package cleanly in `/workspace`, verify all requirements, and finish with a concise summary.\n\n"
    "--- TASK SPECIFICATION ---\n"
)
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write(preamble + sc["prompt"].strip() + "\n")
PY
chmod 0444 "${PROMPT_FILE}"

# 6. Execute egress self-test + OpenCode inside an AIRGAPPED Linux network namespace (`unshare --net`)
#    Inside this netns, the ONLY network interface is loopback (`lo`), and 127.0.0.1:18080 bridges
#    over the Unix socket strictly to the private OpenRouter controller proxy.
START_EPOCH="$(date -u +%s)"
OPENCODE_RC=0
TIMED_OUT=0

VARIANT_FLAG=""
if [[ -n "${MODEL_VARIANT}" ]]; then
  VARIANT_FLAG="--variant ${MODEL_VARIANT}"
fi

cat > /tmp/run-in-netns.sh <<'INNER_EOF'
#!/usr/bin/env bash
set -euo pipefail

ip link set lo up
python3 /usr/local/bin/netns-bridge.py guest "${GUEST_PROXY_PORT}" "${BRIDGE_SOCK}" &
GUEST_PID=$!
trap 'kill "${GUEST_PID}" 2>/dev/null || true' EXIT

for _ in 1 2 3 4 5 6 7 8 9 10; do
  curl -fsS --max-time 2 "http://127.0.0.1:${GUEST_PROXY_PORT}/health" >/dev/null 2>&1 && break
  sleep 0.2
done

# Automated isolation proof as unprivileged trial user inside airgapped netns
python3 - "${GUEST_PROXY_PORT}" "${OUT_DIR}/egress-check.json" "${FABER_ARM}" <<'PYCHECK'
import json, subprocess, sys

port, out_path, arm = sys.argv[1], sys.argv[2], sys.argv[3]

def probe(cmd):
    p = subprocess.run(["su", "-s", "/bin/bash", "trial", "-c", cmd], capture_output=True, text=True)
    return {"rc": p.returncode, "stdout": p.stdout[:300], "stderr": p.stderr[:300]}

ipv4_blocked = probe("curl -sS --max-time 3 https://1.1.1.1")
dns_blocked = probe("curl -sS --max-time 3 https://example.com")
proxy_ok = probe(f"curl -fsS --max-time 5 http://127.0.0.1:{port}/health")
hidden_verifier_blocked = probe("ls /opt/harness/scenarios")
shim_unreadable = probe("cat /opt/faber/bin/faber")
real_dir_hidden = probe("ls /opt/faber/bin-real")
real_bin_unreadable = probe("head -c 16 /opt/faber/bin-real/faber")
real_bin_unexec = probe("/opt/faber/bin-real/faber --version")
shim_exec_ok = probe("/opt/faber/bin/faber --version")
ifaces = probe("ip -o link show")

arm_checks_ok = True
arm_probes = {}
if arm == "no-skills":
    arm_probes["skill_blocked"] = probe("/opt/faber/bin/faber skill list")
    arm_probes["help_skill_blocked"] = probe("/opt/faber/bin/faber help skill")
    arm_checks_ok = all(p["rc"] != 0 for p in arm_probes.values())
elif arm == "diagnostics-only":
    for name, cmd in [
        ("skill_blocked", "/opt/faber/bin/faber skill list"),
        ("help_skill_blocked", "/opt/faber/bin/faber help skill"),
        ("doc_blocked", "/opt/faber/bin/faber doc norma"),
        ("explain_blocked", "/opt/faber/bin/faber explain fn"),
        ("corpus_blocked", "/opt/faber/bin/faber corpus list"),
    ]:
        arm_probes[name] = probe(cmd)
    arm_checks_ok = all(p["rc"] != 0 for p in arm_probes.values())

result = {
    "isolation_mode": "linux_netns_unshare+setgid_exec_only_shim",
    "ablation_arm": arm,
    "ipv4_egress_blocked": ipv4_blocked["rc"] != 0,
    "dns_egress_blocked": dns_blocked["rc"] != 0,
    "proxy_reachable": proxy_ok["rc"] == 0,
    "hidden_verifier_blocked": hidden_verifier_blocked["rc"] != 0,
    "shim_unreadable": shim_unreadable["rc"] != 0,
    "real_dir_hidden": real_dir_hidden["rc"] != 0,
    "real_bin_unreadable": real_bin_unreadable["rc"] != 0,
    "real_bin_unexec": real_bin_unexec["rc"] != 0,
    "shim_exec_ok": shim_exec_ok["rc"] == 0,
    "arm_enforcement_ok": arm_checks_ok,
    "netns_interfaces": ifaces["stdout"].strip(),
    "probes": {
        "ipv4": ipv4_blocked,
        "dns": dns_blocked,
        "proxy": proxy_ok,
        "hidden_verifier": hidden_verifier_blocked,
        "shim_unreadable": shim_unreadable,
        "real_dir_hidden": real_dir_hidden,
        "real_bin_unreadable": real_bin_unreadable,
        "real_bin_unexec": real_bin_unexec,
        "shim_exec_ok": shim_exec_ok,
        **arm_probes,
    },
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

required = [
    result["ipv4_egress_blocked"],
    result["dns_egress_blocked"],
    result["proxy_reachable"],
    result["hidden_verifier_blocked"],
    result["shim_unreadable"],
    result["real_dir_hidden"],
    result["real_bin_unreadable"],
    result["real_bin_unexec"],
    result["shim_exec_ok"],
    result["arm_enforcement_ok"],
]
if not all(required):
    print("FATAL: egress/isolation self-test failed:", json.dumps(result), file=sys.stderr)
    sys.exit(1)
PYCHECK

cat > /tmp/run-opencode.sh <<'OC_EOF'
#!/usr/bin/env bash
set -euo pipefail
export HOME=/home/trial
export XDG_CONFIG_HOME=/home/trial/.config
export XDG_DATA_HOME=/home/trial/.local/share
export XDG_CACHE_HOME=/home/trial/.cache
export PATH=/opt/faber/bin:/usr/local/bin:/usr/bin:/bin
export OPENCODE_DISABLE_MODELS_FETCH=1
export OPENCODE_DISABLE_AUTOUPDATE=1
export NO_COLOR=1
export TERM=dumb
cd /workspace
PROMPT="$(cat /tmp/trial-prompt.txt)"
ARGS=(
  run --pure --auto --format json --thinking
  -m "openrouter/${MODEL_ID}"
  --dir /workspace
  --title "${TRIAL_SLUG}"
)
if [[ -n "${MODEL_VARIANT:-}" ]]; then
  ARGS+=(--variant "${MODEL_VARIANT}")
fi
ARGS+=("${PROMPT}")
exec opencode "${ARGS[@]}"
OC_EOF
chmod 0755 /tmp/run-opencode.sh

timeout --signal=TERM --kill-after=15s "${TRIAL_TIMEOUT_SEC}" \
  su -s /bin/bash trial -c "MODEL_ID='${MODEL_ID}' TRIAL_SLUG='${TRIAL_SLUG}' MODEL_VARIANT='${MODEL_VARIANT}' /tmp/run-opencode.sh" \
  > "${OUT_DIR}/opencode-events.jsonl" 2> "${OUT_DIR}/opencode-stderr.txt"
INNER_EOF
chmod 0700 /tmp/run-in-netns.sh

set +e
GUEST_PROXY_PORT="${GUEST_PROXY_PORT}" \
BRIDGE_SOCK="${BRIDGE_SOCK}" \
OUT_DIR="${OUT_DIR}" \
FABER_ARM="${FABER_ARM}" \
TRIAL_TIMEOUT_SEC="${TRIAL_TIMEOUT_SEC}" \
MODEL_ID="${MODEL_ID}" \
TRIAL_SLUG="${TRIAL_SLUG}" \
MODEL_VARIANT="${MODEL_VARIANT}" \
  unshare --net /tmp/run-in-netns.sh
OPENCODE_RC=$?
set -e

END_EPOCH="$(date -u +%s)"
DURATION_SEC=$((END_EPOCH - START_EPOCH))
if [[ "${OPENCODE_RC}" -eq 124 || "${OPENCODE_RC}" -eq 137 ]]; then
  TIMED_OUT=1
fi

# 7. Export full structured OpenCode session JSON (best-effort, offline)
SESSION_ID="$(python3 - "${OUT_DIR}/opencode-events.jsonl" <<'PY'
import json, sys
try:
    for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        sid = ev.get("sessionID") or ev.get("sessionId") or (ev.get("part") or {}).get("sessionID")
        if sid:
            print(sid)
            break
except FileNotFoundError:
    pass
PY
)"
if [[ -n "${SESSION_ID}" ]]; then
  unshare --net su -s /bin/bash trial -c "
    export HOME=/home/trial XDG_CONFIG_HOME=/home/trial/.config XDG_DATA_HOME=/home/trial/.local/share XDG_CACHE_HOME=/home/trial/.cache
    export OPENCODE_DISABLE_MODELS_FETCH=1 OPENCODE_DISABLE_AUTOUPDATE=1
    opencode export '${SESSION_ID}'
  " > "${OUT_DIR}/opencode-export.json" 2>/dev/null || true
fi

# 8. Run hidden black-box verifier in airgapped netns using real faber binary
VERIFY_CFG="$(python3 - <<'PY'
import json
print(json.dumps({
    "workspace": "/workspace",
    "sandbox_exec_cmd": [],
    "env": {
        "PATH": "/opt/faber/bin-real:/usr/local/bin:/usr/bin:/bin",
        "HOME": "/home/trial",
        "XDG_CACHE_HOME": "/home/trial/.cache",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "NO_COLOR": "1",
        "TERM": "dumb",
    },
}))
PY
)"

set +e
unshare --net bash -c "ip link set lo up && python3 '${SCENARIO_DIR}/verify.py' '${VERIFY_CFG}'" \
  > "${OUT_DIR}/verify.json" 2> "${OUT_DIR}/verify-stderr.txt"
VERIFY_RC=$?
set -e

if [[ "${VERIFY_RC}" -ne 0 || ! -s "${OUT_DIR}/verify.json" ]]; then
  python3 - "${VERIFY_RC}" "${OUT_DIR}/verify-stderr.txt" "${OUT_DIR}/verify.json" <<'PY'
import json, sys
rc = int(sys.argv[1])
err = open(sys.argv[2], encoding="utf-8", errors="replace").read()[:1000]
out = {
    "all_passed": False,
    "passed_checks": 0,
    "total_checks": 1,
    "score": 0.0,
    "verifier_error": f"verify.py exited {rc}: {err}",
    "checks": [],
}
with open(sys.argv[3], "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
PY
fi

# 9. Record trial metadata & package workspace + telemetry into bundle.tar.gz
FABER_VER="$(/opt/faber/bin-real/faber --version 2>/dev/null || echo unknown)"
FABER_BIN_SHA256="$(sha256sum /opt/faber/bin-real/faber | awk '{print $1}')"
OPENCODE_VER="$(/usr/local/bin/opencode --version 2>/dev/null || echo unknown)"

python3 - "${OUT_DIR}/trial-meta.json" \
  "${TRIAL_RUN_ID}" "${TRIAL_SLUG}" "${SCENARIO_ID}" "${FABER_ARM}" "${MODEL_ID}" "${MODEL_VARIANT}" \
  "${MODEL_TIER:-}" "${REPLICATE:-1}" "${TASK_TIER:-0}" "${TASK_SPLIT:-calibration}" \
  "${OPENCODE_RC}" "${TIMED_OUT}" "${DURATION_SEC}" "${SESSION_ID}" \
  "${FABER_RELEASE:-unknown}" "${FABER_VER}" "${FABER_TARBALL_SHA256:-unknown}" "${FABER_BIN_SHA256}" \
  "${OPENCODE_VER}" "${CONTAINER_ARCH:-x86_64-unknown-linux-gnu}" <<'PY'
import datetime as dt, json, sys
(
    out_path, run_id, slug, sc_id, arm, model_id, variant,
    model_tier, replicate, task_tier, task_split,
    oc_rc, timed_out, dur_s, sid,
    frel, fver, ftar_sha, fbin_sha, ocver, arch,
) = sys.argv[1:22]
meta = {
    "schema_version": "1.0",
    "run_id": run_id,
    "trial_slug": slug,
    "task_id": sc_id,
    "scenario_id": sc_id,
    "task_tier": int(task_tier),
    "task_split": task_split,
    "ablation_arm": arm,
    "arm": arm,
    "replicate": int(replicate),
    "model_id": model_id,
    "model_tier": model_tier,
    "model_variant": variant,
    "variant": variant,
    "temperature": None,
    "opencode_exit_code": int(oc_rc),
    "timed_out": bool(int(timed_out)),
    "duration_sec": int(dur_s),
    "wall_s": float(dur_s),
    "session_id": sid,
    "faber_release": frel.strip(),
    "faber_version": fver.strip(),
    "faber_tarball_sha256": ftar_sha.strip(),
    "faber_binary_sha256": fbin_sha.strip(),
    "opencode_version": ocver.strip(),
    "container_arch": arch.strip(),
    "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
PY

tar -czf "${OUT_DIR}/workspace.tar.gz" \
  --exclude='target' \
  --exclude='*.o' \
  -C /workspace . 2>/dev/null || true

BUNDLE_PATH="/tmp/bundle.tar.gz"
tar -czf "${BUNDLE_PATH}" -C "${OUT_DIR}" .

# 10. Upload bundle back to private controller over 6PN (from root netns)
UPLOAD_OK=0
for attempt in 1 2 3; do
  if curl -fsS --max-time 60 \
      -X POST \
      -H "Authorization: Bearer ${TRIAL_TOKEN}" \
      -H "Content-Type: application/gzip" \
      --data-binary "@${BUNDLE_PATH}" \
      "http://[${CONTROLLER_IP}]:${CONTROLLER_PORT}/collect" >/dev/null 2>&1 || \
     curl -fsS --max-time 60 \
      -X POST \
      -H "Authorization: Bearer ${TRIAL_TOKEN}" \
      -H "Content-Type: application/gzip" \
      --data-binary "@${BUNDLE_PATH}" \
      "http://${CONTROLLER_IP}:${CONTROLLER_PORT}/collect" >/dev/null 2>&1; then
    UPLOAD_OK=1
    break
  fi
  sleep 2
done

if [[ "${UPLOAD_OK}" -ne 1 ]]; then
  echo "ERROR: failed to upload trial bundle for ${TRIAL_SLUG}" >&2
  exit 1
fi

echo "TRIAL_DONE ${TRIAL_SLUG} opencode_rc=${OPENCODE_RC} timed_out=${TIMED_OUT} duration=${DURATION_SEC}s"
exit 0
