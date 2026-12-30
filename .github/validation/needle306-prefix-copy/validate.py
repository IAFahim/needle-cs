from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

TARGET = "917382780e8c8f7255c3cf083679d6eedeb5e7c7"
TARGET_TREE = "8b8b28cc1191985e77e145d8c1611b224c2658e1"
BASE = "485e4697a5e422f3fc6b2837c629ea54d4f9ad58"
BASE_TREE = "3dbd0b62b0677fc7e2e3635621ec2b8807baf943"
BRANCH = "refs/heads/dot/needle306-prefix-copy-check"
SOURCE = "src/Needle/SpeechSynthesis.cs"
MIRROR = "unity/com.needle.inference/Runtime/Inference/Core/SpeechSynthesis.cs"
COLLECTOR = "tests/Needle.Tests/SpeechSynthesisCollectorTests.cs"
PROVIDER = "tests/Needle.Tests/SpeechSynthesisProviderTests.cs"
VALIDATION = ".github/validation/needle306-prefix-copy/"
WORKFLOW = ".github/workflows/needle306-prefix-copy-check.yml"
HELPERS = {VALIDATION + n for n in ("CollectorHost.csproj", "IdentityTests.cs", "validate.py")}
A_BLOB = "6141dc7273c94f1d7e0801358930cb86215dc25b"
A_SHA256 = "919116c1c0a36602a3955c5bf709d0533211faad27e6187e46b427a8eae425ae"
B_BLOB = "210a458c0011ad3aebec5e872a289685f4db30b1"
B_SHA256 = "b73063d2cf3b3bf925bb97a84fc1d4ff9611d39f44e2735fd860ca76f5f4df24"
BASE_BLOB = "8cf727feaabd443c6c7e8e7f8cdeebf359b8a10b"
PINNED = {
    SOURCE: A_BLOB, MIRROR: A_BLOB,
    COLLECTOR: "86a912af774eddffbc5c00dccbcd6e939d7b413e",
    PROVIDER: "aba1b2dc1c371c4454de096807d4d5546e4b00b2",
    "Directory.Build.props": "1f06e41ef0ddc3b29089d02a01bafa9e756920c2",
    "src/Needle/Needle.csproj": "9ea7aa0f127e59db56bcc93272a4437182d49620",
    "tools/sync-unity.sh": "06bc45a5934a64da9260e49163fd15ce7371d10a",
    "tools/sync-unity.py": "41e9c6f4fcf16b9b52012e7171f4efa7279ea5d9",
}
SHAPES = (
    (1,), (1023,), (1024,), (1025,), (512, 512), (20, 20),
    (10000, 10000), (16384, 16384), (32768,), (32768, 1, 330, 32768, 3),
    (257,) * 64, (1,) * 65, (1025, 1, 1025), (32768, 1, 32768),
)
PROVIDER_METHODS = (
    "StreamsExactChunksAndOwnsCollectedSamplesButNotBackend",
    "RejectsSelectionRateAndPreCancellationBeforeProviderInvocation",
    "ValidatesBlockAndCountAndFinitePolicyIsExplicit",
    "CancellationAndConsumerExceptionPropagateAndBackendRemainsCallerOwned",
    "SwallowedCallbackFailuresRetainFirstFailureAndRejectSelfReentry",
    "SeparateNestedAndParallelStreamsRemainIndependent",
    "RejectsLateAndOtherThreadCallbacks",
)
FACT_NAMES = {"Needle.Tests.SpeechSynthesisProviderTests." + n for n in PROVIDER_METHODS}
FACT_NAMES.update({
    "Needle.Tests.SpeechSynthesisCollectorTests.EscapedCallbacksDoNotRetainOwnedPcmOrUserSink",
    "Needle.Tests.SpeechSynthesisCollectorTests.MixedRequestsKeepOwnedOutputsIndependent",
    "Needle.Tests.PrefixCopyIdentityTests.ActualProductAssemblyAndRuntimeArePinned",
})
THEORY_NAME = "Needle.Tests.SpeechSynthesisCollectorTests.OwnedOutputUsesOnlyCommonStreamAndExactCollectorArrayAllocations"
EXPECTED_TESTS = len(SHAPES) + len(FACT_NAMES)


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def once(data, old, new):
    require(data.count(old) == 1, "expected one exact literal")
    return data.replace(old, new)


def prefix_copy(data):
    require(blob(data) == A_BLOB and sha(data) == A_SHA256, "wrong draft source")
    old = b"                Array.Resize(ref Pcm, Math.Max(end, growth));"
    new = b"""                int capacity = Math.Max(end, growth);
                if (written == Pcm.Length)
                    Array.Resize(ref Pcm, capacity);
                else
                {
                    var expanded = new float[capacity];
                    Pcm.AsSpan(0, written).CopyTo(expanded);
                    Pcm = expanded;
                }"""
    candidate = once(data, old, new)
    require(blob(candidate) == B_BLOB and sha(candidate) == B_SHA256, "prefix candidate mismatch")
    return candidate


def collector_overlay(data):
    require(blob(data) == PINNED[COLLECTOR], "wrong collector test")
    data = once(data, b"using System;\n", b"using System;\nusing System.Buffers.Binary;\nusing System.Security.Cryptography;\n")
    data = once(data, b"        yield return new object[] { tiny };",
        b"""        yield return new object[] { tiny };
        yield return new object[] { new[] { 1025, 1, 1025 } };
        yield return new object[] { new[] { 32768, 1, 32768 } };""")
    data = once(data, b"        var expected = Speak(backend);",
        b"""        Assert.Equal(int.MinValue, BitConverter.SingleToInt32Bits(Value(0)));
        var expected = Speak(backend);
        int length = 0;
        foreach (int n in blocks) length = checked(length + n);
        Assert.Equal(length, expected.Length);
        Assert.Equal(int.MinValue, BitConverter.SingleToInt32Bits(expected[0]));""")
    data = once(data, b"        Assert.Equal(expected, second);",
        b"""        Assert.Equal(expected, second);
        for (int i = 0; i < second.Length; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(second[i]));""")
    data = once(data,
        b'        Console.WriteLine($"allocated samples={expected.Length} repeats={repeats} owned={actual} common={common} arrays={arrays}");',
        b'        Console.WriteLine($"allocated samples={expected.Length} repeats={repeats} owned={actual} common={common} arrays={arrays} shape={string.Join(",", blocks)} pcm={PcmDigest(expected)}");')
    marker = b"    static readonly AudioSink Discard = static _ => { };"
    data = once(data, marker, b"""    static string PcmDigest(float[] pcm)
    {
        var bytes = new byte[checked(pcm.Length * sizeof(int))];
        for (int i = 0; i < pcm.Length; i++)
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(i * sizeof(int)), BitConverter.SingleToInt32Bits(pcm[i]));
        return Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
    }

""" + marker)
    mixed = b"""
    [Fact]
    public void MixedRequestsKeepOwnedOutputsIndependent()
    {
        var retained = new List<(float[] Pcm, int Length)>();
        foreach (var blocks in new[]
        {
            new[] { 1 }, new[] { 32768 }, new[] { 1025, 1, 1025 },
            new[] { 32768, 1, 32768 }, new[] { 16384, 16384 }, new[] { 1 },
        })
        {
            using var backend = new Backend(blocks);
            int length = 0;
            foreach (int n in blocks) length = checked(length + n);
            var pcm = Speak(backend);
            Assert.Equal(length, pcm.Length);
            Assert.Equal(int.MinValue, BitConverter.SingleToInt32Bits(pcm[0]));
            foreach (var old in retained) Assert.NotSame(old.Pcm, pcm);
            retained.Add((pcm, length));
        }
        foreach (var old in retained)
        {
            Assert.Equal(old.Length, old.Pcm.Length);
            for (int i = 0; i < old.Length; i++)
                Assert.Equal(BitConverter.SingleToInt32Bits(Value(i)), BitConverter.SingleToInt32Bits(old.Pcm[i]));
        }
    }
"""
    require(data.endswith(b"}\n"), "unknown collector class tail")
    return data[:-2] + mixed + b"}\n"


def provider_projection(data):
    require(blob(data) == PINNED[PROVIDER], "wrong provider test")
    first = b"    [Fact]\n    public void PinnedMesmInstallationRejectsUnconfiguredAndIncorrectLocalFiles()"
    last = b"    [Fact]\n    public void StreamsExactChunksAndOwnsCollectedSamplesButNotBackend()"
    require(data.count(first) == data.count(last) == 1 and data.index(first) < data.index(last), "provider projection bounds")
    projected = data[:data.index(first)] + data[data.index(last):]
    found = tuple(re.findall(rb"\[Fact\]\s*public void (\w+)\(", projected))
    require(found == tuple(n.encode() for n in PROVIDER_METHODS), "unexpected provider test names")
    require(not any(word in projected for word in (b"MesmPinnedInstallation", b"SanoExternalInstallationTests", b"File.", b"Directory.")),
            "unrelated installation or file fixture in provider projection")
    return projected


def allowed_materialized(path):
    return (path in HELPERS | {WORKFLOW, COLLECTOR, PROVIDER, "Directory.Build.props",
                              "tools/sync-unity.sh", "tools/sync-unity.py",
                              ".gitattributes", ".gitignore", "README.md", "LICENSE"}
            or path.startswith("src/Needle/")
            or path.startswith("unity/com.needle.inference/Runtime/"))


def pcm_digest(length):
    digest = hashlib.sha256()
    for i in range(length):
        digest.update(struct.pack("<I", 0x80000000) if i % 13 == 0 else struct.pack("<f", (i % 251 - 125) / 128.0))
    return digest.hexdigest()


def parse_trx(path, tfm, assembly_sha):
    tree = ET.parse(path)
    root = tree.getroot()
    namespace = {"t": root.tag.split("}")[0][1:]}
    counters = root.find(".//t:ResultSummary/t:Counters", namespace)
    require(counters is not None, "missing test counters")
    for name in ("total", "executed", "passed"):
        require(int(counters.get(name, "-1")) == EXPECTED_TESTS, "wrong " + name)
    for name in ("failed", "error", "timeout", "aborted", "inconclusive", "notRunnable", "notExecuted", "disconnected"):
        require(int(counters.get(name, "0")) == 0, "nonzero " + name)
    actual_facts = []
    theories = 0
    for case in root.findall(".//t:UnitTestResult", namespace):
        require(case.get("outcome") == "Passed", "nonpassed actual test")
        name = case.get("testName", "")
        if name.startswith(THEORY_NAME + "("):
            theories += 1
        else:
            actual_facts.append(name)
    require(theories == len(SHAPES) and len(actual_facts) == len(FACT_NAMES) and set(actual_facts) == FACT_NAMES,
            "wrong exact test selection")
    stdout = "\n".join(node.text or "" for node in root.findall(".//t:StdOut", namespace))
    ids = re.findall(r"PRODUCT tfm=(\S+) sha=([0-9a-f]{64}) runtime=(\S+)", stdout)
    require(ids == [(tfm, assembly_sha, "10.0.16")], "wrong actual loaded product or runtime")
    rows = {}
    for n, repeats, owned, common, arrays, shape, pcm in re.findall(
        r"allocated samples=(\d+) repeats=(\d+) owned=(\d+) common=(\d+) arrays=(\d+) shape=([0-9,]+) pcm=([0-9a-f]{64})", stdout):
        key = tuple(map(int, shape.split(",")))
        require(key in SHAPES and key not in rows, "unexpected or duplicate allocation shape")
        n, repeats, owned, common, arrays = map(int, (n, repeats, owned, common, arrays))
        require(n == sum(key) and repeats == 16 and common > 0 and arrays > 0 and owned == common + arrays,
                "strict original allocation law")
        require(pcm == pcm_digest(n), "wrong synthetic PCM bit digest")
        rows[key] = (n, repeats, owned, common, arrays, pcm)
    require(set(rows) == set(SHAPES), "missing actual allocation rows")
    return rows


def environment_guard(event, env):
    expected = {
        "GITHUB_REPOSITORY": "IAFahim/needle-cs", "GITHUB_REPOSITORY_OWNER": "IAFahim",
        "GITHUB_ACTOR": "IAFahim", "GITHUB_TRIGGERING_ACTOR": "IAFahim",
        "GITHUB_EVENT_NAME": "push", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_REF": BRANCH,
    }
    return (all(env.get(k) == v for k, v in expected.items()) and
            event.get("created") is True and event.get("deleted") is False and event.get("forced") is False and
            event.get("before") == "0" * 40 and
            event.get("after") == env.get("GITHUB_SHA") and event.get("ref") == BRANCH and
            event.get("repository", {}).get("full_name") == "IAFahim/needle-cs" and
            event.get("sender", {}).get("login") == "IAFahim")


def main():
    root = Path.cwd()
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    require(environment_guard(event, os.environ), "not exact first owner push")
    out = Path(os.environ["RUNNER_TEMP"]) / "needle306-prefix-copy-check"
    require(not out.exists() and not out.is_symlink(), "validation scratch already exists")
    artifacts = out / "artifacts"
    artifacts.mkdir(parents=True)
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    def run(args, log, timeout=240, extra_env=None):
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        result = subprocess.run(args, cwd=root, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=timeout, text=True)
        (artifacts / log).write_text(result.stdout)
        print(result.stdout, end="", flush=True)
        require(result.returncode == 0, f"{log}: exit {result.returncode}")
        return result.stdout
    require(git("rev-parse", "HEAD") == os.environ["GITHUB_SHA"], "validation checkout mismatch")
    require(git("show", "-s", "--format=%P", "HEAD") == TARGET, "not sole exact candidate parent")
    require(git("rev-parse", TARGET + "^{tree}") == TARGET_TREE, "wrong draft tree")
    require(git("rev-parse", BASE + "^{tree}") == BASE_TREE, "wrong accepted tree")
    require(BASE in git("show", "-s", "--format=%P", TARGET).split(), "draft does not contain exact accepted parent")
    require(set(git("diff", "--name-only", TARGET, "HEAD").splitlines()) == HELPERS | {WORKFLOW}, "validation branch changes outside scope")
    require(not git("status", "--porcelain", "--untracked-files=all"), "dirty initial checkout")
    for path in (SOURCE, MIRROR):
        require(git("ls-tree", BASE, "--", path).split()[2] == BASE_BLOB, "wrong accepted context")
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    for path in filter(None, tracked):
        item = root / path
        if item.exists() or item.is_symlink():
            require(allowed_materialized(path) and item.is_file() and not item.is_symlink(), "unexpected materialized file " + path)
        if path.startswith(("src/Needle/", "unity/com.needle.inference/Runtime/")):
            require(item.is_file() and not item.is_symlink(), "missing source file " + path)
    for path, expected in PINNED.items():
        require(blob((root / path).read_bytes()) == expected, "wrong pinned file " + path)
    require(not (root / "global.json").exists(), "unexpected existing global.json")
    (root / "global.json").write_text('{"sdk":{"version":"10.0.405","rollForward":"disable","allowPrerelease":false}}\n')
    require(run(["dotnet", "--version"], "sdk.log").strip() == "10.0.405", "wrong SDK")
    runtimes = run(["dotnet", "--list-runtimes"], "runtime.log")
    require(re.search(r"^Microsoft\.NETCore\.App 10\.0\.16 ", runtimes, re.MULTILINE), "required actual runtime missing")
    run(["bash", "tools/sync-unity.sh", "--check"], "mirror-A.log")
    product = "src/Needle/Needle.csproj"
    run(["dotnet", "restore", product, "--source", "https://api.nuget.org/v3/index.json"], "restore-product.log", timeout=180)
    products = {}
    for arm in ("A", "B"):
        if arm == "B":
            for path in (SOURCE, MIRROR):
                (root / path).write_bytes(prefix_copy((root / path).read_bytes()))
            require(set(git("diff", "--name-only", "HEAD").splitlines()) == {SOURCE, MIRROR}, "unexpected hypothesis change")
            run(["bash", "tools/sync-unity.sh", "--check"], "mirror-B.log")
            (artifacts / "candidate-source.cs").write_bytes((root / SOURCE).read_bytes())
            (artifacts / "candidate-mirror.cs").write_bytes((root / MIRROR).read_bytes())
            (artifacts / "candidate.patch").write_text(git("diff", "HEAD", "--", SOURCE, MIRROR) + "\n")
        run(["dotnet", "build", product, "-c", "Release", "--no-restore", "--no-incremental", "-warnaserror"], f"build-{arm}.log")
        for framework in ("net10.0", "netstandard2.1"):
            source_dll = root / "src/Needle/bin/Release" / framework / "Needle.Inference.dll"
            dll = out / "products" / arm / framework / "Needle.Inference.dll"
            dll.parent.mkdir(parents=True)
            shutil.copyfile(source_dll, dll)
            products[(arm, framework)] = (dll, sha(dll.read_bytes()))
    for framework in ("net10.0", "netstandard2.1"):
        require(products[("A", framework)][1] != products[("B", framework)][1], "stale or identical A/B product")
    collector = artifacts / "SpeechSynthesisCollectorTests.cs"
    provider = artifacts / "SpeechSynthesisProviderTests.cs"
    collector.write_bytes(collector_overlay((root / COLLECTOR).read_bytes()))
    provider.write_bytes(provider_projection((root / PROVIDER).read_bytes()))
    host = root / VALIDATION / "CollectorHost.csproj"
    props = [f"-p:ActualNeedle={products[('A', 'net10.0')][0]}",
             f"-p:CollectorFixture={collector}", f"-p:ProviderFixture={provider}"]
    run(["dotnet", "restore", str(host), "--source", "https://api.nuget.org/v3/index.json", *props], "restore-host.log", timeout=180)
    run(["dotnet", "build", str(host), "-c", "Release", "--no-restore", "-warnaserror", *props], "build-host.log")
    template = host.parent / "bin/Release/net10.0"
    debug = template / "Needle.Inference.pdb"
    if debug.exists():
        debug.unlink()
    host_files = {p.relative_to(template).as_posix(): sha(p.read_bytes()) for p in sorted(template.rglob("*"))
                  if p.is_file() and p.name != "Needle.Inference.dll"}
    require("Needle.Tests.dll" in host_files and "Needle.Tests.runtimeconfig.json" in host_files and "testhost.dll" in host_files,
            "incomplete common host")
    config = json.loads((template / "Needle.Tests.runtimeconfig.json").read_text())["runtimeOptions"]
    require(config.get("rollForward") == "Disable" and config.get("framework", {}).get("version") == "10.0.16",
            "common host runtime not exact")
    settings = config.get("configProperties", {})
    require(settings.get("System.Runtime.TieredCompilation") is False and settings.get("System.Runtime.TieredPGO") is False,
            "common host runtime settings differ")
    (artifacts / "common-host-sha256.json").write_text(json.dumps(host_files, indent=2) + "\n")
    results = {}
    for framework, order in (("net10.0", ("A", "B")), ("netstandard2.1", ("B", "A"))):
        tfm = ".NETCoreApp,Version=v10.0" if framework == "net10.0" else ".NETStandard,Version=v2.1"
        for arm in order:
            run_dir = out / "arms" / f"{arm}-{framework}"
            shutil.copytree(template, run_dir)
            dll, dll_sha = products[(arm, framework)]
            shutil.copyfile(dll, run_dir / "Needle.Inference.dll")
            files = {p.relative_to(run_dir).as_posix(): sha(p.read_bytes()) for p in sorted(run_dir.rglob("*"))
                     if p.is_file() and p.name != "Needle.Inference.dll"}
            require(files == host_files, "different test host bytes")
            require(sha((run_dir / "Needle.Inference.dll").read_bytes()) == dll_sha, "wrong loaded-product file")
            trx_name = f"{arm}-{framework}.trx"
            filter_text = ("FullyQualifiedName~Needle.Tests.SpeechSynthesisCollectorTests|"
                           "FullyQualifiedName~Needle.Tests.SpeechSynthesisProviderTests|"
                           "FullyQualifiedName~Needle.Tests.PrefixCopyIdentityTests")
            run(["dotnet", "vstest", str(run_dir / "Needle.Tests.dll"),
                 "/TestAdapterPath:" + str(run_dir), "/TestCaseFilter:" + filter_text,
                 "/Logger:trx;LogFileName=" + trx_name, "/ResultsDirectory:" + str(artifacts)],
                f"{arm}-{framework}.log", timeout=120,
                extra_env={"NEEDLE_VALIDATION_TFM": tfm, "NEEDLE_VALIDATION_ASSEMBLY_SHA256": dll_sha})
            results[(arm, framework)] = parse_trx(artifacts / trx_name, tfm, dll_sha)
        require(results[("A", framework)] == results[("B", framework)], "paired allocation or synthetic PCM mismatch " + framework)
    summary = {
        "validation_commit": os.environ["GITHUB_SHA"], "draft": TARGET, "draft_tree": TARGET_TREE,
        "accepted_context": BASE, "candidate_source_blob": B_BLOB, "candidate_source_sha256": B_SHA256,
        "collector_fixture_sha256": sha(collector.read_bytes()), "provider_projection_sha256": sha(provider.read_bytes()),
        "common_host_test_sha256": host_files["Needle.Tests.dll"],
        "actual_product_sha256": {f"{arm}-{framework}": value[1] for (arm, framework), value in products.items()},
        "selected_cases_per_arm": EXPECTED_TESTS,
        "strict_allocation_shape_cases_per_arm": len(SHAPES),
        "paired_actual_rows": {framework: [{"shape": list(shape), "samples": row[0], "repeats": row[1],
                                            "owned": row[2], "common": row[3], "arrays": row[4], "pcm_sha256": row[5]}
                                           for shape, row in results[("A", framework)].items()]
                               for framework in ("net10.0", "netstandard2.1")},
        "scope": "model-free synthetic samples only; matching allocation law and PCM, no physical timing or native claim",
    }
    require(all(p.is_file() and not p.is_symlink() for p in artifacts.iterdir()), "unexpected artifact entry")
    (artifacts / "paired-receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    (artifacts / "ARTIFACT-SHA256SUMS").write_text("".join(
        f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(artifacts.iterdir()) if p.is_file()))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
