import re
import sys
from pathlib import Path

MASKS = {"native": 0, "layer0": 1, "later": 0xfe, "all": 0xff}
ROW = re.compile(
    r"NEEDLE_BEAM_ENC (width=\d+ gain=[0-9a-f]{8}) pass=(greedy|beam) layer=([0-7]) "
    r"route=([0-3]) qkv=([0-9a-f]{64}) attention=([0-9a-f]{64})"
)
KEYS = {(decoder_pass, layer) for decoder_pass in ("greedy", "beam") for layer in range(8)}


def check(text, case, mode):
    rows = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("NEEDLE_BEAM_ENC "):
            continue
        match = ROW.fullmatch(line)
        if not match or match[1] != case:
            raise ValueError("malformed or unexpected encoder route row")
        key = match[2], int(match[3])
        if key in rows:
            raise ValueError(f"duplicate route row {key}")
        expected = 2 if MASKS[mode] & (1 << key[1]) else 1
        route = int(match[4])
        if route != expected:
            raise ValueError(f"{mode} {key} route={route}, expected {expected}; not a qualified grouped VNNI run")
        rows[key] = match[5], match[6]
    if rows.keys() != KEYS:
        raise ValueError("missing encoder layer or pass")
    return rows


def compare(native, active, case, mode):
    n, a = check(native, case, "native"), check(active, case, mode)
    for decoder_pass in ("greedy", "beam"):
        if n[decoder_pass, 0][0] != a[decoder_pass, 0][0]:
            raise ValueError(f"{decoder_pass} layer 0 Q/K/V inputs changed")
        if mode == "later" and n[decoder_pass, 0][1] != a[decoder_pass, 0][1]:
            raise ValueError(f"{decoder_pass} native layer 0 output changed")
        first = next((str(layer) for layer in range(8) if n[decoder_pass, layer] != a[decoder_pass, layer]), "none")
        print(f"NEEDLE_BEAM_ENCODER_BOUNDARY mode={mode} pass={decoder_pass} first={first}")


def self_test():
    case = "width=5 gain=3f7eb852"
    def receipt(mask):
        return "\n".join(f"NEEDLE_BEAM_ENC {case} pass={p} layer={l} route={2 if mask & (1 << l) else 1} qkv={'a'*64} attention={'b'*64}"
                         for p, l in sorted(KEYS))
    for label, mask in MASKS.items():
        check(receipt(mask), case, label)
    for bad in (receipt(2), receipt(1).replace("route=2", "route=3", 1), receipt(1).rsplit("\n", 1)[0]):
        try:
            check(bad, case, "layer0")
        except ValueError:
            continue
        raise AssertionError("invalid route coverage passed")
    print("PASS: four valid masks; planted off-by-one, unqualified route and missing row rejected")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    native, active, case, mode = sys.argv[1:]
    compare(Path(native).read_text(encoding="utf-8"), Path(active).read_text(encoding="utf-8"), case, mode)


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(str(error))
