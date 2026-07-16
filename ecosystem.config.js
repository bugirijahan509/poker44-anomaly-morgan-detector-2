// Poker44 miner — per-VPS pm2 config. Runs THIS project's miner axon + auto-retrain daemon.
// Reads .env for the pm2 process name and (optionally) the python interpreter.
// Usage on the VPS:   pm2 start ecosystem.config.js   (after filling .env and installing requirements)
const fs = require("fs");
const path = require("path");
function loadEnv() {
  const out = {};
  try {
    fs.readFileSync(path.join(__dirname, ".env"), "utf8").split("\n").forEach((line) => {
      const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*)\s*$/);
      if (m) out[m[1]] = m[2].trim();
    });
  } catch (e) {}
  return out;
}
const E = loadEnv();
const NAME = E.POKER44_PM2_NAME || "poker44_miner";
const PY = process.env.POKER44_PYTHON || E.POKER44_PYTHON || "python3";
module.exports = {
  apps: [
    { name: NAME, script: "scripts/miner/run/run_miner.sh", interpreter: "bash",
      cwd: __dirname, env: { POKER44_PYTHON: PY }, autorestart: true, max_restarts: 30, restart_delay: 5000 },
    { name: NAME + "_retrain", script: "scripts/miner/retrain/run_retrain.sh", interpreter: "bash",
      cwd: __dirname, env: { POKER44_PYTHON: PY }, autorestart: true, max_restarts: 30, restart_delay: 10000 },
  ],
};
