set -euo pipefail

case_name=Needle.Tests.TriggerTests.WarmNet10TriggerAllocatesNothing
source_line="$(awk '/^[[:space:]]*Assert[.]Equal[(]0L, allocated[)];[[:space:]]*$/ { print NR }' tests/Needle.Tests/TriggerTests.cs)"
if [[ ! "$source_line" =~ ^[1-9][0-9]*$ ]]; then
  echo 'NEEDLE_TRIGGER_DIAG phase=baseline result=unverified_locus'
  exit 0
fi

allocation_failure() {
  awk -v test="$case_name" -v at="$source_line" '
    { sub(/\r$/, "") }
    index($0, "  Failed " test " ") == 1 { blocks++; target=1; next }
    /^  (Passed|Failed|Skipped) / { target=0 }
    target && /^[[:space:]]*Expected:[[:space:]]+0[[:space:]]*$/ { zero++ }
    target && /^[[:space:]]*Actual:[[:space:]]+[1-9][0-9]*[[:space:]]*$/ { if (length($2)<=19) { value=$2; positives++ } }
    target && /at Needle[.]Tests[.]TriggerTests[.]AssertWarmMatchAllocatesNothing[(]/ &&
      $0 ~ ("TriggerTests[.]cs:line " at "[[:space:]]*$") { location++ }
    END { if (blocks==1 && zero==1 && positives==1 && location==1) print value; else exit 1 }
  ' "$1"
}

if ! original="$(allocation_failure "$1")"; then
  echo 'NEEDLE_TRIGGER_DIAG phase=baseline result=not_target_failure'
  exit 0
fi

full_filter="$2"
focused_filter="FullyQualifiedName=$case_name"
capture="$(mktemp)"
trap 'rm -f -- "$capture"' EXIT
echo "NEEDLE_TRIGGER_DIAG phase=baseline result=allocation bytes=$original source_line=$source_line"
probe() {
  local phase="$1" scope="$2" filter="$3" runtime rc=0
  shift 3
  env "$@" dotnet test tests/Needle.Tests -c Release --no-build --no-restore --filter "$filter" \
    --logger 'console;verbosity=normal' -- xUnit.ParallelizeTestCollections=false > "$capture" 2>&1 || rc=$?
  bytes=0
  result=other_failure
  if (( rc == 0 )); then
    result=unverified_pass
    if [[ "$(grep -Fc "  Passed $case_name " "$capture" || :)" == 1 ]]; then result=passed; fi
  elif bytes="$(allocation_failure "$capture")"; then
    result=allocation
  else
    bytes=0
  fi
  runtime="$(sed -nE 's/.*VSTest Adapter.*[(][0-9]+-bit [.]NET (10[.]0[.][0-9]+)[)].*/\1/p' "$capture" | head -n1)"
  printf 'NEEDLE_TRIGGER_DIAG phase=%s scope=%s result=%s exit=%s bytes=%s runtime=%s\n' \
    "$phase" "$scope" "$result" "$rc" "$bytes" "${runtime:-unknown}"
}

probe replay full "$full_filter"
if [[ "$result" != allocation ]]; then exit 0; fi
same=0
if [[ "$bytes" == "$original" ]]; then same=1; fi
echo "NEEDLE_TRIGGER_DIAG phase=replay same_byte_count=$same"

probe focused focused "$focused_filter"
scope=full
filter="$full_filter"
if [[ "$result" == allocation ]]; then scope=focused; filter="$focused_filter"; fi
probe pgo_off "$scope" "$filter" DOTNET_TieredPGO=0
probe tiering_off "$scope" "$filter" DOTNET_TieredCompilation=0
