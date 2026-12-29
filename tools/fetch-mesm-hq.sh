#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
destination="${MESM_HQ_DIR:-$root/ref/mesm}"
revision=ddaed5ab13f595e2913afa1915325c9ee3c14ed0
base="https://huggingface.co/mesmertech/mesm-tts/resolve/$revision"

mode="${1:-}"
if [[ $# -gt 1 || ( -n "$mode" && "$mode" != "--verify" ) ]]; then
  echo "usage: tools/fetch-mesm-hq.sh [--verify]" >&2
  exit 2
fi

files=(
  "LICENSE|11358|cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
  "NOTICE|1886|1df35dd3f7517ba2932c6c56e837ed55c8bc59a4173966b341e95bc5d39c545d"
  "web/v5/models/v59_hq.pdn5|1056430|f8656f9cb331e641b0867854de3d38ec9430eacf8bfb1eac69e36dfc7bc28c89"
  "web/v5/check.json|3499|a24aae7d543dfd44800bd39bd3461ecf7b561922103a00dfdbe59e5208097870"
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
    echo "Missing or incorrect pinned Mesm HQ fixture: $relative" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$path")"
  part="$path.part"
  if ! curl --fail --location --silent --show-error --retry 3 --max-time 120 --proto '=https' --proto-redir '=https' "$base/$relative" -o "$part"; then
    rm -f "$part"
    exit 1
  fi
  if ! matches "$part" "$size" "$expected"; then
    rm -f "$part"
    echo "Downloaded Mesm HQ $relative does not match pinned revision $revision" >&2
    exit 1
  fi
  mv "$part" "$path"
done

echo "Verified Mesm HQ fixture $revision"
