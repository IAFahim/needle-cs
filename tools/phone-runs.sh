set -eu

mask=$1
expected_cpus=$2
ordering=$3
shift 3

telemetry() {
    echo "phone CPH2819 (SD680) run $round $1 $(date -u +%FT%TZ)"
    dumpsys battery | grep -E 'USB powered:|^[[:space:]]+level:|^[[:space:]]+temperature:'
    grep -E '^(MemAvailable|MemFree):' /proc/meminfo
    for zone in /sys/class/thermal/thermal_zone[0-9]*; do
        [ -r "$zone/temp" ] || continue
        echo "${zone##*/} $(cat "$zone/type") $(cat "$zone/temp")"
    done
}

for round in 1 2 3 4 5; do
    cpus=$(taskset "$mask" cat /proc/self/status | awk '/^Cpus_allowed_list:/ { print $2 }')
    if [ "$cpus" != "$expected_cpus" ]; then
        echo "phone CPH2819 (SD680) affinity $cpus differs from $expected_cpus" >&2
        exit 1
    fi
    echo "phone CPH2819 (SD680) run $round CPUs=$cpus"
    telemetry before
    code=0
    if [ "$ordering" = alternating ] && [ "$((round % 2))" -eq 0 ]; then
        NEEDLE_PIN=0 taskset "$mask" "$@" --reverse || code=$?
    else
        NEEDLE_PIN=0 taskset "$mask" "$@" || code=$?
    fi
    telemetry after
    if [ "$code" -ne 0 ]; then exit "$code"; fi
    if [ "$round" -lt 5 ]; then sleep 60; fi
done
