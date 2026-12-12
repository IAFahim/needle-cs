import json
import math
from pathlib import Path
import sys
from collections.abc import Iterator

if not __debug__:
    raise RuntimeError("The typed ABI checker requires assertions.")

def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


decoder = json.JSONDecoder(object_pairs_hook=unique_object, parse_constant=reject_constant)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def physical_lines(path):
    text = Path(path).read_text(encoding="utf-8")
    assert text.endswith("\n"), f"Truncated receipt: {path}"
    return text[:-1].split("\n")


old = [decoder.decode(line) for line in physical_lines(sys.argv[1])[1:]]
typed = iter(physical_lines(sys.argv[2]))
fields = ("success error type function_calls suppressed_calls validation reasoning response "
          "confidence confidence_head confidence_decode prefill_tokens decode_tokens").split()
timing = "time_to_first_token_ms prefill_tps decode_tps total_time_ms".split()
result_keys = set(fields + timing)
assert len(fields) == 13 and len(result_keys) == 17
def check_shape(result, label):
    assert result.keys() == result_keys, f"{label} keys differ: {result.keys() ^ result_keys}"
    assert all(type(result[key]) in (int, float) and math.isfinite(result[key]) for key in timing), label


for i, result in enumerate(old):
    check_shape(result, f"legacy turn {i}")


def raw_call_tokens(text, current):
    assert list(current)[:4] == ["success", "error", "type", "function_calls"]
    marker = '"function_calls":['
    start = text.index(marker) + len(marker)
    for i in range(len(current["function_calls"])):
        prefix = ('{' if i == 0 else ',{') + '"name":'
        assert text.startswith(prefix, start)
        name, end = decoder.raw_decode(text, start + len(prefix))
        arguments = ',"arguments":'
        assert text.startswith(arguments, end)
        arg_start = end + len(arguments)
        _, end = decoder.raw_decode(text, arg_start)
        assert text[end : end + 1] == "}"
        yield name, text[arg_start:end]
        start = end + 1
    assert text[start : start + 1] == "]"

def take(lines: Iterator[str], n: int):
    for _ in range(n):
        yield tuple(map(int, next(lines).split()))
counts = []
for i in range(4):
    current_text = next(typed)
    current = decoder.decode(current_text)
    check_shape(current, f"typed turn {i}")
    count, size = next(take(typed, 1))
    records = list(take(typed, count))
    arena = bytes.fromhex(next(typed))
    assert size == len(arena), (i, size, len(arena))
    observed = []
    end = 0
    for (no, nl, ao, al), (json_name, json_args) in zip(records, raw_call_tokens(current_text, current), strict=True):
        assert no == end and nl >= 0 and al >= 0 and ao == no + nl and ao + al <= len(arena)
        name = arena[no : no + nl].decode()
        args_text = arena[ao : ao + al].decode()
        assert name == json_name and args_text == json_args, (i, name, args_text)
        args = decoder.decode(args_text)
        observed.append({"name": name, "arguments": args})
        end = ao + al
    assert end == len(arena) and canonical(observed) == canonical(current["function_calls"]), (i, observed, current["function_calls"])
    if i < 3:
        changed = [key for key in fields if canonical(current[key]) != canonical(old[i][key])]
        assert not changed, f"typed turn {i} deterministic fields differ: {changed}"
    else:
        assert current["success"] is True and current["type"] == "respond" and not count
    counts.append(count)
expected_counts = [len(result["function_calls"]) for result in old] + [0]
assert list(typed) == [] and counts == expected_counts, (counts, expected_counts)
if "--require-multiple" in sys.argv[3:]:
    assert max(counts) > 1, f"No turn exercised multiple records: {counts}"
print("PASS: callers have fixed 16-byte descriptors; calls per turn =", counts,
      "; all 17 JSON keys and 13 deterministic values unchanged; exact UTF-8 ranges match each decoded JSON call.")
