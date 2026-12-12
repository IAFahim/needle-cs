import json
import pathlib
import sys

def parse(path, rewind_replay=False):
    lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    expected = 5 if rewind_replay else 4
    if len(lines) != expected:
        raise ValueError(f"{path}: expected exactly {expected} output lines, got {len(lines)}")
    tokens = tuple(map(int, lines[0].split(",")))
    if len(tokens) != 8 or min(tokens) < 0 or len(set(tokens)) < 2:
        raise ValueError(f"{path}: invalid greedy token IDs {tokens}")
    fields = ("success", "error", "type", "function_calls", "suppressed_calls", "validation", "reasoning", "response", "prefill_tokens", "decode_tokens")
    turns = []
    for line in lines[1:4]:
        data = json.loads(line)
        if data["success"] is not True or data["decode_tokens"] <= 0 or not data["function_calls"]:
            raise ValueError(f"{path}: failed or empty tool turn")
        turns.append({key: data[key] for key in fields})
    if turns[0] != turns[2] or turns[0]["function_calls"] == turns[1]["function_calls"]:
        raise ValueError(f"{path}: distinct-turn/reset controls failed")
    if rewind_replay:
        clocks = {"time_to_first_token_ms", "prefill_tps", "decode_tps", "total_time_ms"}
        fresh, replay = ({key: value for key, value in json.loads(lines[i]).items() if key not in clocks} for i in (1, 4))
        if json.dumps(fresh, sort_keys=True) != json.dumps(replay, sort_keys=True):
            raise ValueError(f"{path}: undersized completion did not rewind the session")
    return tokens, turns

managed = parse(sys.argv[1])
native = parse(sys.argv[2], rewind_replay=True)
if managed != native:
    raise SystemExit(f"managed != native\n{managed}\n{native}")
print(f"Matched {len(native[0])} greedy token IDs {native[0]} and 3 complete tool turns including the reset replay.")
print("Matched the follow-up after an undersized output buffer to the explicit reset turn.")
