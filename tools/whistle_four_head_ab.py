from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

import whistle_vnni_ab as ab


def require_native_parity(source):
    test_name = "Needle.Tests.AttentionTileTests.WideFourHeadValuesMatchAvx2BitForBit"
    test = subprocess.run(
        ["dotnet", "test", "tests/Needle.Tests", "-c", "Release", "--filter", f"FullyQualifiedName={test_name}",
         "--logger", "console;verbosity=normal", "--", "xUnit.ParallelizeTestCollections=false"],
        cwd=source, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    print(test.stdout, flush=True)
    test.check_returncode()
    passed = re.findall(rf"^\s*Passed {re.escape(test_name)}\(", test.stdout, re.MULTILINE)
    if len(passed) != 7:
        raise RuntimeError("Expected seven executed AVX-512 parity cases.")


def main(baseline, candidate):
    revisions = {"baseline": baseline, "candidate": candidate}
    for label, sha in revisions.items():
        if not re.fullmatch(r"[a-f0-9]{40}", sha):
            raise ValueError(f"Expected a full commit SHA for {label}")
        print(f"{label} {sha}", flush=True)
    ab.ROUNDS = 12
    ab.PROBE = ab.PROBE.replace("!AvxVnni.IsSupported ||", "!AvxVnni.IsSupported || !Simd.Wide ||")
    with tempfile.TemporaryDirectory(prefix="needle-four-head-ab-") as scratch:
        binaries = {}
        archive = Path(scratch) / "source.tar"
        for label, sha in revisions.items():
            source = Path(scratch) / label
            subprocess.run(["git", "archive", "--output", archive, sha], check=True)
            with tarfile.open(archive) as files:
                files.extractall(source, filter="data")
            if label == "candidate":
                require_native_parity(source)
            binaries[label] = ab.publish_probe(source)
        ab.compare(binaries)


if __name__ == "__main__":
    main(*sys.argv[1:])
