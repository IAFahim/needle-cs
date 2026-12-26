import argparse
import pathlib
import subprocess
import sys
import xml.etree.ElementTree as ET

root = pathlib.Path(__file__).resolve().parents[1]
source = root / "src/Needle"
runtime = root / "unity/com.needle.inference/Runtime"
target = runtime / "Inference/Core"


def sources(folder):
    return {path.relative_to(folder) for path in folder.rglob("*.cs")
            if not {"bin", "obj"}.intersection(path.relative_to(folder).parts)}


def mirror(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if b"NEEDLE_SIMD" in data:
        data = b"#if NET10_0_OR_GREATER && !ENABLE_IL2CPP\n#define NEEDLE_SIMD\n#endif\n" + data
    return data


def check_metadata(errors):
    package = runtime / "Inference"
    for asset in [package, *sorted(package.rglob("*"))]:
        if asset.name.endswith((".gen.csproj", ".Analyzers.gen.props")):
            continue
        if asset.suffix == ".meta":
            if not asset.with_suffix("").exists():
                errors.append(f"orphan metadata: {asset.relative_to(root)}")
        elif not asset.with_name(asset.name + ".meta").is_file():
            errors.append(f"import through Unity: {asset.relative_to(root)}")
    if (root / ".git").exists():
        folder = package.relative_to(root).as_posix()
        file = folder
        diff = subprocess.run(
            ["git", "diff", "--no-ext-diff", "--diff-filter=M", "-U0", "HEAD", "--",
             folder + ".meta", folder + "/*.meta"],
            cwd=root, text=True, capture_output=True, check=True)
        for line in diff.stdout.splitlines():
            if line.startswith("+++ "):
                file = line[4:]
            elif line.startswith("-guid:"):
                errors.append(f"changed asset GUID: {file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = sources(source)
    if not expected:
        sys.exit("No engine sources found")
    errors = []
    friends = ET.parse(source / "Needle.csproj").findall(".//InternalsVisibleTo")
    files = {path: mirror(source / path) for path in expected}
    files[pathlib.Path("AssemblyInfo.cs")] = "".join(
        f'[assembly: System.Runtime.CompilerServices.InternalsVisibleTo("{friend.attrib["Include"]}")]\n'
        for friend in friends).encode()
    for path, data in sorted(files.items()):
        output = target / path
        if output.is_file() and output.read_bytes() == data:
            continue
        if args.check:
            errors.append(f"stale or missing: {output.relative_to(root)}")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
    for path in sorted(target.rglob("*")):
        if path.is_file() and path.suffix != ".meta" and path.relative_to(target) not in files:
            errors.append(f"extra mirror file: {path.relative_to(root)}")
    for path in runtime.rglob("*.dll"):
        errors.append(f"unexpected runtime plugin: {path.relative_to(root)}")
    if args.check:
        check_metadata(errors)
    for error in errors:
        print(error, file=sys.stderr)
    print(f"Needle.Inference: {len(expected)} engine files, {len(errors)} problems")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
