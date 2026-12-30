#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
destination="${MESM_V59_DIR:-$root/ref/mesm}"
revision=ddaed5ab13f595e2913afa1915325c9ee3c14ed0
base="https://huggingface.co/mesmertech/mesm-tts/resolve/$revision"

mode="${1:-}"
if [[ $# -gt 1 || ( -n "$mode" && "$mode" != "--verify" ) ]]; then
  echo "usage: tools/fetch-mesm-v59.sh [--verify]" >&2
  exit 2
fi

files=(
  "LICENSE|11358|cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
  "NOTICE|1886|1df35dd3f7517ba2932c6c56e837ed55c8bc59a4173966b341e95bc5d39c545d"
  "web/v5/MANIFEST.json|3617|4bef150f9433b4543b588ade87ba490542fa58886dee1ab962a4939ccaae3324"
  "web/v5/LICENSES.md|1091|fb539f2e7abefb4150db9e2205aa3a7c6854e3bb14b5bae15f7a160f0b1fde46"
  "web/v5/check.json|3499|a24aae7d543dfd44800bd39bd3461ecf7b561922103a00dfdbe59e5208097870"
  "web/v5/engine/pdn_v5.mjs|9104|484ab6104457494709b57e2a209bfa54868ca18f23a2283813da0510c12ad5b4"
  "web/v5/engine/pdn_v5.wasm|131579|c8e4a60f1c2ceefa0a5842d6f6891041dbce403c48caec3dd6bddbd2d459e872"
  "web/v5/engine/pdn_v5_r.wasm|140532|c9e1b27a8efa1f6ce0f1f144ce164cd809b7c95d23e1b5ab72f87d1aa50a7035"
  "web/v5/frontend/us_neon.plx3|440605|282215a2c8dff0bdabe12c454a40026a3fb2d620d7a3e1725cf02366fda174d3"
  "web/v5/models/v59_hq.pdn5|1056430|f8656f9cb331e641b0867854de3d38ec9430eacf8bfb1eac69e36dfc7bc28c89"
  "web/v5/models/v59_turbo.pdn5|661202|a56ecdf8870b1c4957565f1e0eb04e24ead77610ebbb4d57263e098819489335"
)

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

matches() {
  [[ -f "$1" ]] && [[ "$(wc -c < "$1" | tr -d '[:space:]')" == "$2" ]] && [[ "$(sha256_of "$1")" == "$3" ]]
}

for entry in "${files[@]}"; do
  IFS='|' read -r relative size expected <<< "$entry"
  path="$destination/$relative"
  if matches "$path" "$size" "$expected"; then continue; fi
  if [[ "$mode" == "--verify" ]]; then
    echo "Missing or incorrect pinned Mesm v5.9 fixture: $relative" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$path")"
  part="$path.part"
  if ! curl --fail --location --silent --show-error --retry 3 --max-time 120 --proto '=https' --proto-redir '=https' "$base/$relative" -o "$part"; then
    rm -f "$part"
    exit 1
  fi
  if ! matches "$part" "$size" "$expected"; then
    echo "Downloaded Mesm v5.9 $relative does not match pinned revision $revision" >&2
    rm -f "$part"
    exit 1
  fi
  mv "$part" "$path"
done

echo "Verified Mesm v5.9 fixture $revision"
