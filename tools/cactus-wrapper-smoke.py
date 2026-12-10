import argparse
import hashlib
import importlib.util
from importlib import metadata as distributions
import json
import math
import os
import platform
import re
import shutil
import sys
import wave
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = "tests/fixtures/voice"
WAVS = {
    "open-window.wav": ("please open the window", "d1bd5978ecfe16f018f2a335b941949bd4335403da5e51e39b283979f0c08237"),
    "the-test.wav": ("this is the test", "705b9a5229acf6a111ff27f02d5c36374497783e10ef559a286b5d0cd5929c61"),
}
MODELS = {"needle3": "hf/needle3.cact", "whistle": "hf/whistle/whistle.cact"}
FILES = {"wrapper.whl", "libcactus.so", "needle3.cact", "whistle.cact", "tools.json", *WAVS}
CONTRACT = ("tools/cactus-wrapper-smoke.py", "tools/resolve-cactus.py", "tools/ref.lock", "tools/tools.json",
            "tools/fetch.sh", "tools/fetch-engine4.sh", "tools/cactus-wrapper-deps.txt",
            ".github/workflows/cactus-current.yml", *(f"{FIXTURES}/{f}" for f in WAVS))
TEXT = [
    ("what's it like in Lagos right now?", [("get_weather", {"city": "lagos"})]),
    ("set a timer for 12 minutes and play some Miles Davis",
     [("set_timer", {"minutes": 12}), ("play_music", {"query": "miles davis"})]),
]


def require(test, message):
    if not test:
        raise ValueError(message)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def unique_keys(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, f"duplicate JSON key: {key}")
        out[key] = value
    return out


def read_json(path):
    require(path.stat().st_size < 2**20, f"oversize JSON: {path.name}")
    return json.loads(path.read_text(), object_pairs_hook=unique_keys)


def hex_is(value, count=64):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{count}}}", value) is not None


def load_receipt(path):
    receipt = read_json(path)
    require(set(receipt) == {"package", "version", "wheel", "fetcher_shape_sha256", "native", "models"}, "unexpected receipt fields")
    wheel = receipt["wheel"]
    version = receipt["version"]
    require(receipt["package"] == "cactus-compute" and isinstance(version, str) and
            re.fullmatch(r"(?:[0-9]+!)?[0-9]+(?:\.[0-9]+){0,5}(?:\.post[0-9]+)?", version), "invalid stable package")
    name = f"cactus_compute-{version}-py3-none-any.whl"
    url = urlsplit(wheel["url"])
    require(set(wheel) == {"name", "sha256", "size", "url"} and wheel["name"] == name and hex_is(wheel["sha256"]) and
            type(wheel["size"]) is int and 0 < wheel["size"] <= 16 * 1024**2 and
            (url.scheme, url.netloc, url.query, url.fragment) == ("https", "files.pythonhosted.org", "", "") and
            re.fullmatch(r"/packages/[a-f0-9]{2}/[a-f0-9]{2}/[a-f0-9]{60}/" + re.escape(name), url.path),
            "untrusted PyPI wheel identity")
    native = receipt["native"]
    require(set(native) == {"version", "revision", "manifest_sha256"} and
            isinstance(native["version"], str) and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", native["version"]) and
            hex_is(native["revision"], 40) and hex_is(native["manifest_sha256"]) and hex_is(receipt["fetcher_shape_sha256"]),
            "invalid native receipt")
    require(set(receipt["models"]) == MODELS.keys() and all(
        set(m) == {"revision", "sha256"} and hex_is(m["revision"], 40) and hex_is(m["sha256"])
        for m in receipt["models"].values()), "invalid model receipt")
    return receipt


def identity(receipt):
    current = sha_bytes(canonical(receipt))
    contract = {name: sha_file(ROOT / name) for name in CONTRACT}
    candidate = sha_bytes(canonical({"receipt": current, "contract": contract}))
    return current, candidate


def decide(event, approved, candidate):
    require(not approved or hex_is(approved), "invalid approval fingerprint")
    return not (event == "schedule" and approved == candidate)


def resolver_module():
    spec = importlib.util.spec_from_file_location("cactus_resolver", ROOT / "tools/resolve-cactus.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage(args, receipt, current, candidate):
    require(args.expected_receipt == current and args.expected_candidate == candidate, "trusted receipt or contract fingerprint mismatch")
    resolver = resolver_module()
    row = receipt["wheel"]
    if args.wheel:
        require(args.wheel.stat().st_size == row["size"], "wrapper wheel size mismatch")
        wrapper = args.wheel.read_bytes()
    else:
        wrapper = resolver.download(row["url"], "files.pythonhosted.org")
    require(len(wrapper) == row["size"] and sha_bytes(wrapper) == row["sha256"], "wrapper wheel checksum mismatch")
    metadata = {"info": {"name": "cactus-compute"}, "releases": {receipt["version"]: [
        {"filename": row["name"], "size": row["size"], "url": row["url"], "digests": {"sha256": row["sha256"]}, "yanked": False}
    ]}}
    lock = (ROOT / "tools/ref.lock").read_text()
    require(resolver.resolve(metadata, lambda *_: wrapper, lock) == receipt, "wrapper pins do not reproduce the resolved receipt")
    native = receipt["native"]
    native_dir = args.ref_dir / "native4"
    manifest = native_dir / "manifest.json"
    require(sha_file(manifest) == native["manifest_sha256"], "native manifest checksum mismatch")
    data = read_json(manifest)
    require(data["version"] == native["version"] and data["api"] == "cactus", "native manifest identity mismatch")
    native_name = f"cactus_runtime-{native['version']}-py3-none-manylinux2014_x86_64.whl"
    entry = data["files"][f"python/{native_name}"]
    native_wheel = native_dir / native_name
    require(native_wheel.stat().st_size == entry["size"] and sha_file(native_wheel) == entry["sha256"], "runtime wheel checksum mismatch")
    with ZipFile(native_wheel) as archive:
        members = [m for m in archive.infolist() if m.filename.rsplit("/", 1)[-1] == "libcactus.so"]
        require(len(members) == 1 and 0 < members[0].file_size < 16 * 1024**2, "invalid native library member")
        payload = archive.read(members[0])
    require(payload[:6] == b"\x7fELF\x02\x01" and payload[18:20] == bytes((62, 0)), "expected Linux x86-64 library")
    require(sha_bytes(payload) == sha_file(native_dir / "libcactus.so"), "staged native library is not from verified wheel")
    sources = {f"{m}.cact": args.ref_dir / rel for m, rel in MODELS.items()}
    for m in MODELS:
        require(sha_file(sources[f"{m}.cact"]) == receipt["models"][m]["sha256"], f"{m} weights checksum mismatch")
    for name, (_, digest) in WAVS.items():
        sources[name] = ROOT / FIXTURES / name
        require(sha_file(sources[name]) == digest, f"bad synthetic audio: {name}")
    sources["tools.json"] = ROOT / "tools/tools.json"
    args.out.mkdir()
    (args.out / "wrapper.whl").write_bytes(wrapper)
    (args.out / "libcactus.so").write_bytes(payload)
    for name, source in sources.items():
        shutil.copyfile(source, args.out / name)
    shutil.copyfile(Path(__file__), args.out / "cactus-wrapper-smoke.py")
    seal = {"candidate": candidate, "receipt": current, "package": receipt["version"], "native": native["version"],
            "files": {name: sha_file(args.out / name) for name in sorted(FILES | {"cactus-wrapper-smoke.py"})}}
    sealed = canonical(seal)
    (args.out / "seal.json").write_bytes(sealed)
    print(sha_bytes(sealed))


def normalized(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def folded(v):
    if isinstance(v, str):
        return v.casefold()
    if isinstance(v, dict):
        return {k: folded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [folded(x) for x in v]
    return v


def run_probe(args):
    stage = args.stage.resolve()
    require(platform.system() == "Linux" and platform.machine() == "x86_64", "unsupported wrapper smoke platform")
    devices = {line.split(":")[0].strip() for line in Path("/proc/net/dev").read_text().splitlines()[2:]}
    require(devices == {"lo"} and len(Path("/proc/net/route").read_text().splitlines()) <= 1,
            "wrapper smoke requires a network namespace with no external interface or route")
    seal_path = stage / "seal.json"
    require(hex_is(args.seal) and sha_file(seal_path) == args.seal, "staging seal mismatch")
    seal = read_json(seal_path)
    require(seal["candidate"] == args.expected_candidate, "incorrect staged candidate")
    require(set(seal["files"]) == FILES | {"cactus-wrapper-smoke.py"}, "unexpected sealed files")
    for name, digest in seal["files"].items():
        require(sha_file(stage / name) == digest, f"staged {name} checksum mismatch")
    require(sha_file(Path(__file__)) == seal["files"]["cactus-wrapper-smoke.py"], "probe executable not from sealed inputs")
    sentinel = {"CACTUS_LIB_PATH": "libcactus.so", "CACTUS_NEEDLE_WEIGHTS": "needle3.cact", "CACTUS_WHISTLE_WEIGHTS": "whistle.cact"}
    os.environ.update({k: str(stage / v) for k, v in sentinel.items()}, HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", CACTUS_TELEMETRY="0")
    depend = str(args.deps.resolve())
    sys.path[:0] = [str(stage / "wrapper.whl"), depend]
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    installed = {canonicalize_name(d.metadata["Name"]): d.version for d in distributions.distributions(path=[depend])}
    wrapper_metadata = tuple(distributions.distributions(path=[str(stage / "wrapper.whl")]))
    require(len(wrapper_metadata) == 1 and wrapper_metadata[0].version == seal["package"] and
            canonicalize_name(wrapper_metadata[0].metadata["Name"]) == "cactus-compute", "incorrect wrapper METADATA")
    for dep in map(Requirement, wrapper_metadata[0].requires or []):
        if dep.marker and not dep.marker.evaluate({"extra": ""}):
            continue
        available = installed.get(canonicalize_name(dep.name))
        require(available and dep.specifier.contains(available), f"sealed dependency input does not satisfy {dep}")
    import cactus
    import pydantic
    require(cactus.__version__ == seal["package"] and cactus.__file__.startswith(str(stage / "wrapper.whl") + "/"),
            "did not import the exact staged Cactus wheel")
    cactus.set_threads(1)
    replies = []
    with cactus.Needle(tools=(stage / "tools.json").read_text(), auto_date=False, stateless=True) as needle:
        for query, want in TEXT:
            r = needle.complete(query)
            calls = [(c["name"], folded(c["arguments"])) for c in r["function_calls"]]
            bad = r.get("validation") or {}
            confidence = r.get("confidence")
            require(r["success"] is True and calls == want and not r.get("suppressed_calls") and
                    not bad.get("ungrounded") and not bad.get("negation") and
                    type(confidence) in (float, int) and math.isfinite(confidence) and .5 <= confidence <= 1,
                    f"bad Needle result for {query!r}: {calls}, confidence={confidence!r}")
            replies.append({"query": query, "calls": calls, "confidence": confidence})
    whistle = cactus.Whistle()
    speech = []
    for name, (want, digest) in WAVS.items():
        clip = stage / name
        require(sha_file(clip) == digest, f"bad synthetic audio: {name}")
        with wave.open(str(clip), "rb") as wav:
            require((wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (1, 16000, 2), "expected 16 kHz mono PCM16")
            duration = wav.getnframes() / 16000
        result = whistle.transcribe(str(clip), language="en", word_timestamps=True)
        if args.plant_false_transcript and name == "open-window.wav":
            want = "please close the door"
        actual = normalized(result["text"])
        require(actual == want and result["language"] == "en", f"unexpected transcript for {name}: got {actual!r}, wanted {want!r}")
        words = result["words"]
        require([normalized(w["word"]) for w in words] == want.split() and all(
            0 <= w["start"] <= w["end"] <= duration + .08 and 0 <= w["probability"] <= 1 for w in words
        ) and all(a["start"] <= b["start"] for a, b in zip(words, words[1:])), f"bad word receipt for {name}")
        speech.append({"fixture": name, "sha256": digest, "text": result["text"], "words": words})
    empty = whistle.transcribe([0.0] * 8000, language="en", word_timestamps=True)
    require(not empty["text"].strip() and not empty.get("words"), "nonempty transcription for silence")
    print(json.dumps(dict(candidate=seal["candidate"], receipt=seal["receipt"], version=cactus.__version__,
                          native=seal["native"], python=platform.python_version(), pydantic=pydantic.__version__,
                          needles=replies, speeches=speech, silent=True), sort_keys=True, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser()
    commands = p.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--receipt", type=Path, required=True)
    plan.add_argument("--event", required=True)
    plan.add_argument("--approved", default="")
    prepare = commands.add_parser("stage")
    for name in ("receipt", "ref-dir", "out"):
        prepare.add_argument(f"--{name}", type=Path, required=True)
    prepare.add_argument("--wheel", type=Path)
    prepare.add_argument("--expected-receipt", required=True)
    prepare.add_argument("--expected-candidate", required=True)
    probe = commands.add_parser("probe")
    probe.add_argument("--stage", type=Path, required=True)
    probe.add_argument("--deps", type=Path, required=True)
    probe.add_argument("--seal", required=True)
    probe.add_argument("--expected-candidate", required=True)
    probe.add_argument("--plant-false-transcript", action="store_true")
    args = p.parse_args()
    if args.command == "probe":
        run_probe(args)
    else:
        receipt = load_receipt(args.receipt)
        current, candidate = identity(receipt)
        if args.command == "stage":
            stage(args, receipt, current, candidate)
        else:
            print(json.dumps(dict(receipt=current, candidate=candidate, approved=args.approved or None,
                                  run=decide(args.event, args.approved, candidate)), sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"Cactus wrapper smoke refused: {exc}")
