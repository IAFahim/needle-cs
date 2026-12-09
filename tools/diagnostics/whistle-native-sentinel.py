import hashlib
import re
import sys
from pathlib import Path

BEAM = "d80503fae866d2414e46bae3682100679cd778ac674ab85a41cdec6074c67bc4"
GREEDY = "21520292d9e940e604ba3511305af34f10e014c8c1a211adf8b01903d876b30d"
D = "[0-9a-f]{64}"
SHA = "[0-9a-f]{40}"
TARGET = r"Needle\.Tests\.SpeechTests\.BeamSearchRecoversWordsGreedyDecodingMisses\(beamWidth: 6, gain: 1\)"
NATIVE_CASE = re.compile(r"^\s+Failed " + TARGET + r" \[[^\r\n\]]+\]\s*$", re.MULTILINE)
NATIVE_ERROR = re.compile(
    r"^[ \t]+Error Message:\s*\n[ \t]*beam: ([^\n]+)\n[ \t]*greedy: ([^\n]+)"
    r"\n[ \t]*Stack Trace:", re.MULTILINE
)
MODES = ("native", "layer0", "later", "all")
MODE = "(?:" + "|".join(MODES) + ")"
PASS = r"(?:beam|greedy)"
POLICY = r"(?:neutral|default|serial|float-attention|no-evex|scalar)"
CASE = r"width=[56] gain=[0-9a-f]{8}"
SELECTED = "width=6 gain=3f800000"
CASES = {"width=5 gain=3f7eb852", "width=5 gain=3f800000", "width=5 gain=3f80a3d7",
         "width=6 gain=3f7ae148", SELECTED}
RECEIPT = re.compile(
    rf"NEEDLE_BEAM_RECEIPT runtime=([0-9.]+) tier=([A-Za-z0-9]+) ({CASE}) greedy=({D}) beam=({D})"
    r" reason=(none|greedy-recovered|beam-missed)"
)
HEADER = re.compile(rf"NEEDLE_BEAM_ENCODER_MODE mode=({MODE}) exit=([01])")
RC = re.compile(r"NEEDLE_BEAM_ENCODER_CHECK verified_modes=4 original_status=1")
BOUNDARY = re.compile(
    rf"NEEDLE_BEAM_ENCODER_BOUNDARY mode=({MODE}) pass=({PASS}) first_qkv=(?:[0-7]|none)"
    r" first_attention=(?:[0-7]|none)"
)
ALLOWED = tuple(re.compile(form) for form in (
    rf"NEEDLE_BEAM_CHECKOUT sha={SHA} tree={SHA}",
    rf"NEEDLE_BEAM_FIXTURE sha256={D} path=(?:hf/whistle/whistle\.cact|audio/(?:test_long|record)\.wav)",
    r"attempt=[1-5] exit=[0-9]{1,3}",
    rf"NEEDLE_BEAM_STAGE {CASE} pass=(?:input|beam|greedy) stage=[a-z0-9_]+ count=[0-9]+ sha256={D}",
    rf"NEEDLE_BEAM_CONTROL policy={POLICY} exit=[0-9]{{1,3}} elapsed_s=[0-9]+",
    rf"NEEDLE_BEAM_TAIL_CASE {CASE}",
    rf"NEEDLE_BEAM_TAIL_CHECK policy={POLICY} exit=[0-9]{{1,3}} rows=[0-9]+ hash={D}",
    rf"NEEDLE_BEAM_TAIL_VERIFIED policy={POLICY}",
    rf"NEEDLE_BEAM_ENCODER_MODE mode={MODE} exit=[0-9]{{1,3}}",
    rf"NEEDLE_BEAM_ENC {CASE} pass={PASS} layer=[0-7] route=[0-3] qkv={D} attention={D}",
    r"NEEDLE_BEAM_ENCODER_CHECK (?:unstable_native_repeat=[0-5]|incomplete_or_unqualified|neutral_changed_behavior)",
    r"NEEDLE_BEAM_TRACE neutral_did_not_reproduce_uninstrumented_failure",
)) + (RECEIPT, BOUNDARY, RC)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def qualify(status, text):
    if status == 0:
        return "native-green"
    if status != 1:
        return "different-native-exit"
    if not re.search(r"^\[xUnit\.net [^\]]+\].*\(64-bit \.NET 10\.0\.16\)\s*$", text, re.MULTILINE):
        return "unexpected-runtime"
    for name, expected in (("Total tests", "119"), ("Passed", "118"), ("Failed", "1")):
        if re.findall(rf"^[ \t]*{name}:[ \t]*([0-9]+)[ \t]*$", text, re.MULTILINE) != [expected]:
            return "unexpected-native-counts"
    sections = tuple(NATIVE_CASE.finditer(text))
    if len(sections) != 1:
        return "unexpected-native-case"
    error = NATIVE_ERROR.match(text[sections[0].end():].lstrip("\n"))
    if not error or (digest(error[1]), digest(error[2])) != (BEAM, GREEDY):
        return "unexpected-native-digest"
    return "qualified"


def split_verification(status, lines):
    if status != 1:
        return "wrong-split-exit"
    selected = [(i, line) for i, line in enumerate(lines) if line.startswith("NEEDLE_BEAM_TAIL_CASE")]
    if len(selected) != 1 or selected[0][1] != f"NEEDLE_BEAM_TAIL_CASE {SELECTED}":
        return "wrong-selected-case"
    headers = [(i, HEADER.fullmatch(line)) for i, line in enumerate(lines)
               if line.startswith("NEEDLE_BEAM_ENCODER_MODE")]
    if any(match is None for _, match in headers) or tuple(match[1] for _, match in headers) != MODES:
        return "bad-mode-headers"
    if selected[0][0] >= headers[0][0] or headers[0][1][2] != "1":
        return "bad-native-mode-order-or-exit"
    endings = [(i, line) for i, line in enumerate(lines)
               if line.startswith("NEEDLE_BEAM_ENCODER_CHECK")]
    if len(endings) != 1 or not RC.fullmatch(endings[0][1]) or endings[0][0] <= headers[-1][0]:
        return "bad-verification-marker"

    cuts = [index for index, _ in headers] + [endings[0][0]]
    blocks = [lines[a + 1:b] for a, b in zip(cuts, cuts[1:])]
    receipt_lines = [line for line in blocks[0] if line.startswith("NEEDLE_BEAM_RECEIPT")]
    receipts = [RECEIPT.fullmatch(line) for line in receipt_lines]
    if len(receipts) != 5 or any(m is None for m in receipts) or {m[3] for m in receipts} != CASES:
        return "bad-native-receipt-shape"
    if [m.groups() for m in receipts if m[6] != "none" or m[3] == SELECTED] != [
        ("10.0.16", "Avx512Vnni", SELECTED, GREEDY, BEAM, "beam-missed")
    ]:
        return "native-receipt-mismatch"

    if sum(line.startswith("NEEDLE_BEAM_ENCODER_BOUNDARY") for line in lines) != 8:
        return "bad-boundary-coverage"
    for mode, block in zip(MODES, blocks):
        boundaries = [BOUNDARY.fullmatch(line) for line in block if line.startswith("NEEDLE_BEAM_ENCODER_BOUNDARY")]
        if len(boundaries) != 2 or any(m is None or m[1] != mode for m in boundaries) or {
            m[2] for m in boundaries
        } != {"beam", "greedy"}:
            return "bad-boundary-coverage"
    return "verified"


def publish_split(status, text):
    raw = text.splitlines()
    verdict = split_verification(status, raw)
    lines = tuple(line for line in raw if any(pattern.fullmatch(line) for pattern in ALLOWED))
    print(*lines, sep="\n", end="\n" if lines else "")
    if verdict == "verified":
        print(f"NEEDLE_SENTINEL split_exit={status} split=verified")
    else:
        print(f"NEEDLE_SENTINEL split_exit={status} split=incomplete reason={verdict}")


def main():
    mode, code, path = sys.argv[1:]
    status = int(code)
    raw = Path(path)
    if raw.stat().st_size > 16 * 1024 * 1024:
        print("NEEDLE_SENTINEL oversized-output")
        return 2
    text = raw.read_text(encoding="utf-8", errors="replace")
    if mode == "split":
        publish_split(status, text)
        return 0
    assert mode == "native"
    result = qualify(status, text)
    print(f"NEEDLE_SENTINEL native_exit={status} native={result}")
    if result == "qualified":
        print(f"NEEDLE_SENTINEL width=6 gain=3f800000 beam={BEAM} greedy={GREEDY}")
    return 0 if result == "qualified" else 2


if __name__ == "__main__":
    raise SystemExit(main())
