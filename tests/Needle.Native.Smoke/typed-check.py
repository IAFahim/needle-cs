import json
from pathlib import Path
import sys
from collections.abc import Iterator

if not __debug__:
    raise RuntimeError("The typed ABI checker requires assertions.")

old = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()[1:]]
typed = iter(Path(sys.argv[2]).read_text(encoding="utf-8").splitlines())
fields = ("success error type function_calls suppressed_calls validation reasoning response "
          "confidence confidence_head confidence_decode prefill_tokens decode_tokens").split()
timing = "time_to_first_token_ms prefill_tps decode_tps total_time_ms".split()
result_keys = set(fields + timing)
assert len(fields) == 13 and len(result_keys) == 17
for i, result in enumerate(old):
    assert result.keys() == result_keys, f"legacy turn {i} keys differ: {result.keys() ^ result_keys}"
def take(lines: Iterator[str], n: int):
    for _ in range(n):
        yield tuple(map(int, next(lines).split()))
counts = []
for i in range(4):
    current_text = next(typed)
    current = json.loads(current_text)
    assert current.keys() == result_keys, f"typed turn {i} keys differ: {current.keys() ^ result_keys}"
    count, size = next(take(typed, 1))
    records = list(take(typed, count))
    arena = bytes.fromhex(next(typed))
    assert size == len(arena), (i, size, len(arena))
    observed = []
    end = 0
    for no, nl, ao, al in records:
        assert no == end and nl >= 0 and al >= 0 and ao == no + nl and ao + al <= len(arena)
        name = arena[no : no + nl].decode()
        args_text = arena[ao : ao + al].decode()
        assert '"arguments":' + args_text in current_text, (i, args_text)
        args = json.loads(args_text)
        observed.append({"name": name, "arguments": args})
        end = ao + al
    assert end == len(arena) and observed == current["function_calls"], (i, observed, current["function_calls"])
    if i < 3:
        changed = [key for key in fields if current[key] != old[i][key]]
        assert not changed, f"typed turn {i} deterministic fields differ: {changed}"
    else:
        assert current["success"] and current["type"] == "respond" and not count
    counts.append(count)
expected_counts = [len(result["function_calls"]) for result in old] + [0]
assert list(typed) == [] and counts == expected_counts, (counts, expected_counts)
if "--require-multiple" in sys.argv[3:]:
    assert max(counts) > 1, f"No turn exercised multiple records: {counts}"
print("PASS: callers have fixed 16-byte descriptors; calls per turn =", counts,
      "; all 17 JSON keys and 13 deterministic values unchanged; exact UTF-8 ranges match each decoded JSON call.")
