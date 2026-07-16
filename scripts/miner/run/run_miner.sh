#!/bin/bash
# Poker44 miner launcher — reads all identity/operational values from .env.
# Safe to start under pm2 before wallets are configured: if the wallet is not
# set yet it idles (pm2 stays "online", no crash loop, no bittensor import)
# until you fill .env and `pm2 restart` it.

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

# Load .env (strict key/value; values are filled in by the operator).
if [ -f "$REPO_ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$REPO_ROOT/.env"
  set +a
fi

PYTHON="${POKER44_PYTHON:-python3}"
NETUID="${POKER44_NETUID:-126}"
NETWORK="${POKER44_NETWORK:-finney}"
WALLET_NAME="${POKER44_WALLET_NAME:-}"
HOTKEY="${POKER44_WALLET_HOTKEY:-}"
AXON_PORT="${POKER44_AXON_PORT:-}"
ALLOWED_VALIDATOR_HOTKEYS="${POKER44_ALLOWED_VALIDATOR_HOTKEYS:-}"

export PYTHONPATH="$REPO_ROOT"

if [ -z "$WALLET_NAME" ] || [ -z "$HOTKEY" ] || [ -z "$AXON_PORT" ]; then
  echo "[run_miner] .env not fully configured (need POKER44_WALLET_NAME, POKER44_WALLET_HOTKEY, POKER44_AXON_PORT)."
  echo "[run_miner] Miner is idle. Fill .env and run: pm2 restart ${POKER44_PM2_NAME:-poker44_miner}"
  # Idle without importing bittensor so the process stays light.
  while true; do sleep 3600; done
fi

MINER_ARGS=(
  --netuid "$NETUID"
  --wallet.name "$WALLET_NAME"
  --wallet.hotkey "$HOTKEY"
  --subtensor.network "$NETWORK"
  --axon.port "$AXON_PORT"
  --logging.debug
)

if [ -n "$ALLOWED_VALIDATOR_HOTKEYS" ]; then
  read -r -a VH <<< "$ALLOWED_VALIDATOR_HOTKEYS"
  MINER_ARGS+=(--blacklist.allowed_validator_hotkeys "${VH[@]}")
else
  MINER_ARGS+=(--blacklist.force_validator_permit)
fi

echo "[run_miner] launching netuid=$NETUID wallet=$WALLET_NAME hotkey=$HOTKEY port=$AXON_PORT"
exec "$PYTHON" neurons/miner.py "${MINER_ARGS[@]}"
