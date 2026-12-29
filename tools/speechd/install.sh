#!/usr/bin/env bash
set -euo pipefail

MODE="native"
MESM_DIR="${MESM_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/mesm-tts}"
CONF_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/speech-dispatcher"
MOD_DIR="$HOME/.local/libexec/speech-dispatcher-modules"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
HF_BASE="https://huggingface.co/mesmertech/mesm-tts/resolve/main"
NEEDLE_BIN="${NEEDLE_BIN:-$REPO_ROOT/out/aot/needle}"

for arg in "$@"; do
  case "$arg" in
    --native) MODE="native" ;;
    --node) MODE="node" ;;
    -h|--help)
      echo "Usage: $0 [--native|--node]"
      echo "  --native  Install NativeAOT needle speechd (Heart + Heart-Turbo, ~2.2 MB weights)"
      echo "  --node    Install Node.js sd_mesm.mjs (11 voices including Phonon, ~57 MB weights)"
      exit 0
      ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

download() {
  local rel="$1"
  local dst="$MESM_DIR/$rel"
  if [[ -s "$dst" ]]; then return 0; fi
  mkdir -p "$(dirname "$dst")"
  curl -fL --retry 3 -o "$dst.tmp" "$HF_BASE/$rel"
  mv "$dst.tmp" "$dst"
}

mkdir -p "$MESM_DIR" "$MOD_DIR" "$CONF_DIR/modules"

download "LICENSE"
download "NOTICE"
download "web/v5/models/v59_hq.pdn5"
download "web/v5/models/v59_turbo.pdn5"
download "web/v5/frontend/us_neon.plx3"

if [[ "$MODE" == "native" ]]; then
  if [[ ! -x "$NEEDLE_BIN" ]]; then
    echo "Publishing NativeAOT needle CLI to $REPO_ROOT/out/aot..."
    dotnet publish "$REPO_ROOT/src/Needle.Cli" -c Release -o "$REPO_ROOT/out/aot"
    NEEDLE_BIN="$REPO_ROOT/out/aot/needle"
  fi
  install -m 0755 "$NEEDLE_BIN" "$MESM_DIR/needle"
  cat > "$MOD_DIR/sd_mesm" <<EOF
#!/usr/bin/env bash
export MESM_DIR="$MESM_DIR"
exec "$MESM_DIR/needle" speechd "\$@"
EOF
  chmod +x "$MOD_DIR/sd_mesm"
else
  NODE_BIN="${NODE_BIN:-$(command -v node || true)}"
  if [[ -z "$NODE_BIN" ]]; then
    echo "Node.js is required for --node mode (or use --native)." >&2
    exit 1
  fi
  for f in \
    web/v5/paradee.mjs \
    web/v5/engine/pdn_v5.mjs \
    web/v5/engine/pdn_v5.wasm \
    web/v5/engine/pdn_v5_r.wasm \
    web/v5/frontend/plx3.mjs \
    web/v5/frontend/plx3_nn.wasm \
    web/v5/frontend/tokenizer.json \
    web/v5/frontend/tokenizer.mjs \
    web/pv/pv.mjs \
    web/pv/engine/pdn.wasm \
    web/pv/engine/pdn_r.wasm \
    voices.json \
    web/voices/hadley.pdn \
    web/voices/everly.pdn \
    web/voices/wren.pdn \
    web/voices/miles.pdn \
    web/voices/trevor.pdn \
    web/voices/bryony.pdn \
    web/voices/maeve.pdn \
    web/voices/edwin.pdn \
    web/voices/hugh.pdn
  do
    download "$f"
  done
  install -m 0644 "$SCRIPT_DIR/sd_mesm.mjs" "$MESM_DIR/sd_mesm.mjs"
  cat > "$MOD_DIR/sd_mesm" <<EOF
#!/usr/bin/env bash
export MESM_DIR="$MESM_DIR"
exec "$NODE_BIN" "$MESM_DIR/sd_mesm.mjs" "\$@"
EOF
  chmod +x "$MOD_DIR/sd_mesm"
fi

cat > "$CONF_DIR/modules/mesm.conf" <<'EOF'
DefaultVoice "Heart"
EOF

if [[ -f "$CONF_DIR/speechd.conf" && ! -f "$CONF_DIR/speechd.conf.bak" ]]; then
  cp "$CONF_DIR/speechd.conf" "$CONF_DIR/speechd.conf.bak"
fi

cat > "$CONF_DIR/speechd.conf" <<EOF
AddModule "mesm" "$MOD_DIR/sd_mesm" "mesm.conf"
DefaultModule "mesm"
DefaultLanguage "en-US"
EOF

if command -v systemctl >/dev/null 2>&1 && systemctl --user status speech-dispatcher.service >/dev/null 2>&1; then
  systemctl --user restart speech-dispatcher.service || true
fi

echo "Installed Mesm-TTS Speech Dispatcher module ($MODE mode)."
echo "Test with: spd-say -O && spd-say -L && spd-say \"Hello from Mesm TTS\""
