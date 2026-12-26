#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"

mode="pack"
case "${1:-}" in
  "") ;;
  --dlls-only) mode="dlls-only" ;;
  --check) mode="check" ;;
  --stamp) mode="stamp" ;;
  *) echo "usage: tools/pack-unity.sh [--dlls-only | --check | --stamp]" >&2; exit 2 ;;
esac

if [ "$mode" = "check" ]; then
  tools/sync-unity.sh --check
elif [ "$mode" = "pack" ]; then
  tools/sync-unity.sh
fi

analyzers="unity/com.needle.inference/Analyzers"
gen_dll="$analyzers/Needle.Generators.dll"

sha256_stdin() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum | cut -d' ' -f1; else shasum -a 256 | cut -d' ' -f1; fi
}

source_files() {
  if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git ls-files --cached --others --exclude-standard -- "$1" Directory.Build.props Directory.Build.targets
  else
    find "$1" -type f; ls Directory.Build.props Directory.Build.targets 2>/dev/null || true
  fi | grep -v -E '(^|/)(bin|obj)/' | LC_ALL=C sort -u
}

source_stamp() {
  local f
  source_files "$1" | while IFS= read -r f; do
    [ -f "$f" ] || continue
    printf '%s  %s\n' "$(tr -d '\r' < "$f" | sha256_stdin)" "$f"
  done | sha256_stdin
}

gen_stamp="gen-sha256:$(source_stamp src/Needle.Generators)"

if [ "$mode" = "stamp" ]; then
  echo "$gen_stamp"
  exit 0
fi

dll_stamp() {
  if [ -f "$1" ]; then LC_ALL=C grep -a -o "$2-sha256:[0-9a-f]\{64\}" "$1" | head -n 1 || true; fi
}

check_dll() {
  local found
  found="$(dll_stamp "$1" "${2%%-sha256:*}")"
  if [ ! -f "$1" ]; then
    echo "pack-unity: $1 is missing." >&2
    return 1
  elif [ "$found" != "$2" ]; then
    echo "pack-unity: $1 is stale (built from ${found:-unstamped sources}, current sources are $2)." >&2
    return 1
  fi
  echo "ok $1 ($2)"
}

if [ "$mode" = "check" ]; then
  bad=0
  check_dll "$gen_dll" "$gen_stamp" || bad=1
  if [ "$bad" != 0 ]; then
    echo "pack-unity: run tools/pack-unity.sh and commit the generator under $analyzers." >&2
    exit 1
  fi
  exit 0
fi

if [ "$mode" = "pack" ] && [ "$(dll_stamp "$gen_dll" gen)" = "$gen_stamp" ]; then
  echo "ok $gen_dll ($gen_stamp)"
  exit 0
fi

dotnet build src/Needle.Generators -c Release --nologo -v q "-p:NeedleSourceStamp=$gen_stamp" -p:ContinuousIntegrationBuild=true -p:DebugType=none \
  --artifacts-path "$root/out/pack-unity/gen"

built_gen="$(find "$root/out/pack-unity/gen/bin" -name Needle.Generators.dll | head -n 1)"
[ -n "$built_gen" ] || { echo "pack-unity: the generator build produced no Needle.Generators.dll" >&2; exit 1; }
mkdir -p "$analyzers"
cp "$built_gen" "$gen_dll"
echo "packed $gen_dll ($gen_stamp)"
