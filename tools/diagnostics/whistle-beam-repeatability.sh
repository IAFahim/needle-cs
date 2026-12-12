#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
export NEEDLE_BEAM_RECEIPT=1

checkout="$(git rev-parse HEAD)"
test "$checkout" = "${GITHUB_SHA:-$checkout}"
printf 'NEEDLE_BEAM_CHECKOUT sha=%s tree=%s\n' "$checkout" "$(git rev-parse 'HEAD^{tree}')"
for fixture in hf/whistle/whistle.cact audio/test_long.wav audio/record.wav; do
  hash="$(sha256sum "ref/$fixture" | cut -d' ' -f1)"
  bytes="$(wc -c < "ref/$fixture" | tr -d '[:space:]')"
  test "$(awk -v f="$fixture" '$1=="file" && $6==f {print $2, $3}' tools/ref.lock)" = "$hash $bytes"
  printf 'NEEDLE_BEAM_FIXTURE sha256=%s path=%s\n' "$hash" "$fixture"
done
filter=FullyQualifiedName=Needle.Tests.SpeechTests.BeamSearchRecoversWordsGreedyDecodingMisses
pattern='NEEDLE_BEAM_RECEIPT runtime=[^[:space:]]+ tier=[^[:space:]]+ width=[1-9][0-9]* gain=[0-9a-f]{8} greedy=[0-9a-f]{64} beam=[0-9a-f]{64} reason=(none|greedy-recovered|beam-missed)'
run_receipt() {
  status=0
  log="$(env "$@" dotnet test tests/Needle.Tests -c Release --filter "$filter" --logger 'console;verbosity=detailed' "${reuse[@]}" --blame-hang --blame-hang-timeout 90s --blame-hang-dump-type none -- xUnit.ParallelizeTestCollections=false 2>&1)" || status=$?
  receipt="$(sed -nE "s/^[[:space:]]*($pattern)[[:space:]]*$/\1/p" <<< "$log" | LC_ALL=C sort)"
}
first=
failed=0
failure_tier=
failure_receipt=
failure_status=
witness_repeat=0
expected_cases=$'width=5 gain=3f7eb852\nwidth=5 gain=3f800000\nwidth=5 gain=3f80a3d7\nwidth=6 gain=3f7ae148\nwidth=6 gain=3f800000'
for attempt in 1 2 3 4 5; do
  reuse=()
  if (( attempt > 1 )); then reuse=(--no-build --no-restore); fi
  run_receipt NEEDLE_BEAM_STAGE_RECEIPT=0
  cases="$(cut -d' ' -f4,5 <<< "$receipt" | LC_ALL=C sort -u)"
  printf 'attempt=%s exit=%s\n%s\n' "$attempt" "$status" "$receipt"
  if (( status != 0 )) && [[ -z "$failure_receipt" && "$cases" == "$expected_cases" && "$(wc -l <<< "$receipt")" == 5 ]] &&
     grep -Eq '^[[:space:]]*Total tests:[[:space:]]*5[[:space:]]*$' <<< "$log" &&
     grep -Eq '^[[:space:]]*Failed:[[:space:]]*[1-5][[:space:]]*$' <<< "$log" &&
     grep -Eq ' reason=(greedy-recovered|beam-missed)$' <<< "$receipt"; then
    failure_tier="$(awk 'NF {sub(/^tier=/, "", $3); print $3}' <<< "$receipt" | LC_ALL=C sort -u)"
    failure_receipt="$receipt"
    failure_status="$status"
  fi
  if [[ -n "$failure_receipt" && "$status" == "$failure_status" && "$receipt" == "$failure_receipt" ]]; then
    witness_repeat=$(( witness_repeat + 1 ))
  fi
  if (( status != 0 )) || [[ "$cases" != "$expected_cases" || "$(wc -l <<< "$receipt")" != 5 ]] ||
     grep -Eq ' reason=(greedy-recovered|beam-missed)$' <<< "$receipt" ||
     ! grep -Eq '^[[:space:]]*Total tests:[[:space:]]*5[[:space:]]*$' <<< "$log" ||
     ! grep -Eq '^[[:space:]]*Passed:[[:space:]]*5[[:space:]]*$' <<< "$log"; then
    failed=1
    continue
  fi
  if [[ -z "$first" ]]; then first="$receipt"; fi
  if [[ "$receipt" != "$first" ]]; then failed=1; fi
done
if [[ -n "$failure_receipt" ]]; then
  tail_case="$(awk '$NF=="reason=beam-missed" &&
    (($4=="width=5" && $5=="gain=3f7eb852") || ($4=="width=6" && $5=="gain=3f800000")) {
      print $4, $5; exit
    }' <<< "$failure_receipt")"
  tail_width="$(cut -d' ' -f1 <<< "$tail_case" | cut -d= -f2)"
  expected_shapes="$(awk '
    { print $0, "pass=input stage=pcm count=384000";
      for (p=1;p<=2;p++) {
        pass=(p==1 ? "greedy" : "beam");
        prefix=$0 " pass=" pass " stage=";
        print prefix "mel count=192000"; print prefix "stem count=153600";
        for (l=0;l<8;l++) print prefix "layer" l " count=614400";
        print prefix "encoder count=153600"; print prefix "memory count=153600";
        print prefix "cross_key0 count=115200"; print prefix "cross_value_last count=153600";
        print prefix "logits_bos count=8199"; print prefix "logits_tag count=8199";
      }
    }' <<< "$expected_cases" | LC_ALL=C sort)"
  stage_rows() {
    sed -nE 's/^[[:space:]]*(NEEDLE_BEAM_STAGE width=[0-9]+ gain=[0-9a-f]{8} pass=(input|greedy|beam) stage=[a-z0-9_]+ count=[0-9]+ sha256=[0-9a-f]{64})[[:space:]]*$/\1/p' | LC_ALL=C sort
  }
  control() {
    local policy="$1" started=$SECONDS stages shapes
    shift
    run_receipt "$@" NEEDLE_BEAM_STAGE_RECEIPT=1
    stages="$(stage_rows <<< "$log")"
    control_stages="$stages"
    shapes="$(sed -nE 's/^NEEDLE_BEAM_STAGE (.*) sha256=[0-9a-f]{64}$/\1/p' <<< "$stages" | LC_ALL=C sort)"
    printf 'NEEDLE_BEAM_CONTROL policy=%s exit=%s elapsed_s=%s\n%s\n%s\n' "$policy" "$status" "$(( SECONDS - started ))" "$receipt" "$stages"
    [[ "$shapes" == "$expected_shapes" && "$(wc -l <<< "$receipt")" == 5 &&
       "$(cut -d' ' -f4,5 <<< "$receipt" | LC_ALL=C sort -u)" == "$expected_cases" ]] ||
      { printf 'NEEDLE_BEAM_TRACE policy=%s unexpected_fixture_case_or_stage_coverage\n' "$policy"; return 1; }
  }
  recovery_control() {
    local policy="$1"
    control "$@" || return 1
    if [[ -z "${recovery_policy:-}" && "$status" == 0 ]] &&
       grep -Eq '^[[:space:]]*Total tests:[[:space:]]*5[[:space:]]*$' <<< "$log" &&
       grep -Eq '^[[:space:]]*Passed:[[:space:]]*5[[:space:]]*$' <<< "$log" &&
       ! grep -Eq ' reason=(greedy-recovered|beam-missed)$' <<< "$receipt" &&
       [[ "$(cut -d' ' -f2 <<< "$receipt" | LC_ALL=C sort -u)" == "$(cut -d' ' -f2 <<< "$failure_receipt" | LC_ALL=C sort -u)" &&
          "$(grep -F ' pass=input stage=pcm ' <<< "$control_stages")" == \
          "$(grep -F ' pass=input stage=pcm ' <<< "$neutral_stages")" ]]; then
      shift
      recovery_policy="$policy"
      recovery_env=("$@")
      recovery_receipt="$receipt"
      recovery_stages="$control_stages"
    fi
  }
  prepare_tail_trace() {
    trace_patch="$PWD/tools/diagnostics/whistle-beam-trace.patch"
    test "$(git hash-object --no-filters "$trace_patch")" = e8d9b33cadf1e5118eded3022814a03832311333 || return 1
    test "$(git rev-parse HEAD:Directory.Build.props)" = 1f06e41ef0ddc3b29089d02a01bafa9e756920c2 || return 1
    test "$(git rev-parse HEAD:src/Needle/Whistle.Decode.cs)" = 91732b327a2958fcefd68ce8df89458c79b7f822 || return 1
    test "$(git rev-parse HEAD:src/Needle/Whistle.cs)" = bd49f4f6babc663661606735d4976fe9ede3eab1 || return 1
    test "$(git rev-parse HEAD:src/Needle/Blocks.cs)" = f9d15fa145d570df5a0740e2f61fbd5172c5fd13 || return 1
    test "$(git rev-parse HEAD:tests/Needle.Tests/SpeechTests.cs)" = 3a52a119048e64085112a3bcfac6009e1731abd0 || return 1
    encoder_patch="$PWD/tools/diagnostics/whistle-beam-encoder.patch"
    test "$(git hash-object --no-filters "$encoder_patch")" = a6b736d440fa9f45d0475dcf628b29c6170f7725 || return 1
    trace_checkout="$(mktemp -d)" || return 1
    trap 'rm -rf -- "$trace_checkout"' EXIT
    git archive HEAD | tar -xf - -C "$trace_checkout" || return 1
    git -C "$trace_checkout" -c init.templateDir= init -q || return 1
    git -C "$trace_checkout" apply --whitespace=error-all "$trace_patch" || return 1
    git -C "$trace_checkout" apply --whitespace=error-all "$encoder_patch" || return 1
    mkdir -p "$trace_checkout/ref/hf/whistle" "$trace_checkout/ref/audio" || return 1
    cp ref/hf/whistle/whistle.cact "$trace_checkout/ref/hf/whistle/" || return 1
    cp ref/audio/{record.wav,test_long.wav} "$trace_checkout/ref/audio/"
  }
  tail_trace() {
    local policy="$1" expected_status="$2" expected_receipt="$3" expected_stages="$4" tail_status=0 tail_log tail_cases
    local tail_reuse=()
    shift 4
    if [[ "$policy" != default ]]; then tail_reuse=(--no-build --no-restore); fi
    tail_log="$(cd "$trace_checkout" && env "$@" NEEDLE_BEAM_STAGE_RECEIPT=1 NEEDLE_BEAM_TAIL_CASE="$tail_case" dotnet test tests/Needle.Tests -c BeamTrace --filter "$filter" --logger 'console;verbosity=detailed' "${tail_reuse[@]}" --blame-hang --blame-hang-timeout 90s --blame-hang-dump-type none -- xUnit.ParallelizeTestCollections=false 2>&1)" || tail_status=$?
    tail_cases="$(sed -nE "s/^[[:space:]]*($pattern)[[:space:]]*$/\1/p" <<< "$tail_log" | LC_ALL=C sort)"
    tail_rows="$(sed -nE 's/^[[:space:]]*NEEDLE_BEAM_TAIL ((cross( [0-9a-f]{64}){4})|([0-9]{3} ((logits|top|prune)( [0-9a-f]{64}){2}|rank [0-9a-f]{64}))|(end [1-9][0-9]* [012]))[[:space:]]*$/\1/p' <<< "$tail_log" |
      awk '$1=="cross" { print "0000 0", $0; next }
           $1=="end" { print "9999 0", $0; next }
           { print "1"$1, ($2=="logits"?1:$2=="top"?2:$2=="rank"?3:4), $0 }' |
      LC_ALL=C sort)"
    if [[ -z "$tail_rows" ]] ||
       ! awk -v width="$tail_width" '
        $3=="cross" { cross++; next }
        $3=="end" { end++; last=$4; next }
        $4=="logits" { k=$3 FS $5; if (++logits[k] != 1) bad=1; l[$3]++; next }
        $4=="top" { k=$3 FS $5; if (++top[k] != 1) bad=1; t[$3]++; next }
        $4=="rank" { r[$3]++; next }
        $4=="prune" { p[$3]++; next }
        END {
          if (cross!=1 || end!=1 || last<1 || last>128 || bad) exit 1
          for (k in logits) if (top[k]!=1) exit 1
          for (k in top) if (logits[k]!=1) exit 1
          for (i=0; i<last; i++) {
            s=sprintf("%03d",i)
            if (l[s]<1 || l[s]>width || l[s]!=t[s] || r[s]!=1 || p[s]!=1) exit 1
          }
          for (s in p) if (s+0>=last) exit 1
          for (s in l) if (s+0>=last) exit 1
          for (s in r) if (s+0>=last) exit 1
        }' <<< "$tail_rows" ||
       [[ "$(wc -l <<< "$tail_cases")" != 5 ||
           "$(cut -d' ' -f4,5 <<< "$tail_cases" | LC_ALL=C sort -u)" != "$expected_cases" ]] ||
       ! grep -Eq '^[[:space:]]*Total tests:[[:space:]]*5[[:space:]]*$' <<< "$tail_log"; then
      printf 'NEEDLE_BEAM_TAIL_CHECK policy=%s exit=%s incomplete_trace\n' "$policy" "$tail_status"
      return 1
    fi
    if [[ "$tail_status" != "$expected_status" || "$tail_cases" != "$expected_receipt" ||
          "$(stage_rows <<< "$tail_log")" != "$expected_stages" ]]; then
      printf 'NEEDLE_BEAM_TAIL_CHECK policy=%s instrumented_behavior_changed\n' "$policy"
      return 1
    fi
    printf 'NEEDLE_BEAM_TAIL_CHECK policy=%s exit=%s rows=%s hash=%s\n' "$policy" "$tail_status" "$(wc -l <<< "$tail_rows")" "$(printf '%s\n' "$tail_rows" | sha256sum | cut -d' ' -f1)"
    printf 'NEEDLE_BEAM_TAIL_VERIFIED policy=%s\n' "$policy"
  }
  encoder_split() {
    local mode probe_status probe_log rows stages shapes selected_inputs baseline_inputs fail_count pass_count
    local -a modes=(native layer0 later all)
    if [[ "$witness_repeat" != 5 ]]; then
      printf 'NEEDLE_BEAM_ENCODER_CHECK unstable_native_repeat=%s\n' "$witness_repeat"
      return 1
    fi
    python tools/diagnostics/whistle-beam-encoder-mask.py --self-test || return 1
    baseline_inputs="$(grep -E ' stage=(pcm|mel|stem) ' <<< "$neutral_stages")"
    for mode in "${modes[@]}"; do
      probe_status=0
      probe_log="$(cd "$trace_checkout" && env -u NEEDLE_NOVNNI NEEDLE_BEAM_STAGE_RECEIPT=1 NEEDLE_BEAM_ENCODER_CASE="$tail_case" NEEDLE_BEAM_ENCODER_ATTENTION="$mode" \
        dotnet test tests/Needle.Tests -c BeamTrace --filter "$filter" --logger 'console;verbosity=detailed' --no-build --no-restore --blame-hang --blame-hang-timeout 90s --blame-hang-dump-type none -- xUnit.ParallelizeTestCollections=false 2>&1)" || probe_status=$?
      printf '%s\n' "$probe_log" > "$trace_checkout/encoder-$mode.log"
      rows="$(sed -nE "s/^[[:space:]]*($pattern)[[:space:]]*$/\1/p" <<< "$probe_log" | LC_ALL=C sort)"
      stages="$(stage_rows <<< "$probe_log")"
      selected_inputs="$(grep -E ' stage=(pcm|mel|stem) ' <<< "$stages")"
      shapes="$(sed -nE 's/^NEEDLE_BEAM_STAGE (.*) sha256=[0-9a-f]{64}$/\1/p' <<< "$stages")"
      printf 'NEEDLE_BEAM_ENCODER_MODE mode=%s exit=%s\n%s\n' "$mode" "$probe_status" "$rows"
      if [[ "$selected_inputs" != "$baseline_inputs" || "$shapes" != "$expected_shapes" ||
            "$(wc -l <<< "$rows")" != 5 || "$(cut -d' ' -f4,5 <<< "$rows" | LC_ALL=C sort -u)" != "$expected_cases" ]] ||
         ! grep -Eq '^[[:space:]]*Total tests:[[:space:]]*5[[:space:]]*$' <<< "$probe_log"; then
        printf 'NEEDLE_BEAM_ENCODER_CHECK mode=%s bad_stage_or_case_coverage\n' "$mode"
        return 1
      fi
      if [[ "$(cut -d' ' -f2-5 <<< "$rows")" != "$(cut -d' ' -f2-5 <<< "$failure_receipt")" ||
            "$(grep -vF " $tail_case " <<< "$rows")" != "$(grep -vF " $tail_case " <<< "$failure_receipt")" ||
            "$(grep -vF " $tail_case " <<< "$stages")" != "$(grep -vF " $tail_case " <<< "$neutral_stages")" ]]; then
        printf 'NEEDLE_BEAM_ENCODER_CHECK mode=%s runtime_tier_or_nonselected_case_changed\n' "$mode"
        return 1
      fi
      fail_count="$(grep -Ec ' reason=(greedy-recovered|beam-missed)$' <<< "$rows" || true)"
      pass_count=$(( 5 - fail_count ))
      if (( fail_count == 0 )); then
        [[ "$probe_status" == 0 ]] && grep -Eq '^[[:space:]]*Passed:[[:space:]]*5[[:space:]]*$' <<< "$probe_log" || return 1
      else
        [[ "$probe_status" == "$failure_status" ]] && grep -Eq "^[[:space:]]*Failed:[[:space:]]*$fail_count[[:space:]]*$" <<< "$probe_log" || return 1
        if (( pass_count != 0 )); then grep -Eq "^[[:space:]]*Passed:[[:space:]]*$pass_count[[:space:]]*$" <<< "$probe_log" || return 1; fi
      fi
      if [[ "$mode" == native && ("$probe_status" != "$failure_status" || "$rows" != "$failure_receipt" ||
                                  "$stages" != "$neutral_stages") ]]; then
        printf 'NEEDLE_BEAM_ENCODER_CHECK neutral_changed_behavior\n'
        return 1
      fi
      grep -F 'NEEDLE_BEAM_ENC ' <<< "$probe_log" || return 1
      python tools/diagnostics/whistle-beam-encoder-mask.py "$trace_checkout/encoder-native.log" \
        "$trace_checkout/encoder-$mode.log" "$tail_case" "$mode" || return 1
    done
    printf 'NEEDLE_BEAM_ENCODER_CHECK verified_modes=4 original_status=%s\n' "$failure_status"
  }
  compare_tail() {
    local policy="$1"
    awk -v policy="$policy" 'NR==FNR { native[FNR]=$0; count=FNR; next }
         !found && native[FNR]!=$0 {
           print "NEEDLE_BEAM_TAIL_FIRST policy=" policy " native=" (FNR<=count ? native[FNR] : "missing") " control=" $0
           found=1
         }
         END {
           if (!found && FNR<count) print "NEEDLE_BEAM_TAIL_FIRST policy=" policy " native=" native[FNR+1] " control=missing"
           else if (!found) print "NEEDLE_BEAM_TAIL_FIRST policy=" policy " identical"
         }' <(printf '%s\n' "$native_tail") <(printf '%s\n' "$tail_rows")
  }
  reuse=(--no-build --no-restore)
  if control neutral && [[ "$status" == "$failure_status" && "$receipt" == "$failure_receipt" ]]; then
    neutral_stages="$control_stages"
    serial_receipt=
    if control serial NEEDLE_BEAM_PARALLEL=0; then
      serial_status="$status"
      serial_receipt="$receipt"
      serial_stages="$control_stages"
    else
      failed=1
    fi
    case "$failure_tier" in
      AvxVnni|AvxVnniInt8|Avx512Vnni) recovery_control float-attention NEEDLE_NOVNNI=1 NEEDLE_TIER="$failure_tier" || failed=1 ;;
    esac
    if [[ "$failure_tier" == Avx512Vnni ]]; then
      control no-evex -u NEEDLE_TIER NEEDLE_NOEVEX=1 || failed=1
    fi
    recovery_control scalar NEEDLE_SCALAR=1 NEEDLE_TIER=Scalar || failed=1
    if [[ -n "$tail_case" ]]; then
      printf 'NEEDLE_BEAM_TAIL_CASE %s\n' "$tail_case"
      if ! prepare_tail_trace; then
        printf 'NEEDLE_BEAM_TAIL_CHECK scratch instrumentation unavailable or pins differ\n'
      elif tail_trace default "$failure_status" "$failure_receipt" "$neutral_stages"; then
        native_tail="$tail_rows"
        case "$failure_tier" in
          AvxVnni|AvxVnniInt8|Avx512Vnni)
            if ! encoder_split; then printf 'NEEDLE_BEAM_ENCODER_CHECK incomplete_or_unqualified\n'; fi ;;
        esac
        if [[ -n "$serial_receipt" ]] && tail_trace serial "$serial_status" "$serial_receipt" "$serial_stages" NEEDLE_BEAM_PARALLEL=0; then
          compare_tail serial
        fi
        if [[ -z "${recovery_policy:-}" ]]; then
          printf 'NEEDLE_BEAM_TAIL_RECOVERY unavailable\n'
        elif tail_trace "$recovery_policy" 0 "$recovery_receipt" "$recovery_stages" "${recovery_env[@]}"; then
          compare_tail "$recovery_policy"
        fi
      fi
    fi
  else
    printf 'NEEDLE_BEAM_TRACE neutral_did_not_reproduce_uninstrumented_failure\n'
    failed=1
  fi
fi
test "$failed" = 0
