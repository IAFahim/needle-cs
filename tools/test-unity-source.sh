#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tools/check-unity-source.sh
editor="$PWD/out/unity-source/UNITY_EDITOR"
portable="$PWD/out/unity-source/ENABLE_IL2CPP"
dotnet build tests/Needle.Tests -c Release -p:NeedlePackageAssembly="$editor/Needle.Inference.dll"
tests="$editor/tests/net10.0"
cmp "$editor/Needle.Inference.dll" "$tests/Needle.Inference.dll"
options=(RunConfiguration.TreatNoTestsAsError=true xUnit.ParallelizeTestCollections=false)
echo "CoreCLR source assembly: full suite"
dotnet vstest "$tests/Needle.Tests.dll" -- "${options[@]}"
echo "IL2CPP symbols on the managed test runner: model and portable kernels"
portable_cases=(
    ParityTests
    ChunkParityTests
    BatchedDecodeTests.EngineBatchMatchesSingleFeed
    SessionTests
    KernelTests.HadamardIsOrthonormalAndSelfInverse
    KernelTests.FakeA8SnapsToTheInt8Grid
)
filter=""
for name in "${portable_cases[@]}"; do
    filter+="${filter:+|}FullyQualifiedName~Needle.Tests.$name"
done
probe=$(mktemp -d "$portable/tests.XXXXXXXX")
trap 'rm -rf "$probe"' EXIT
cp -R "$tests/." "$probe/"
cp "$portable/Needle.Inference.dll" "$probe/"
dotnet vstest "$probe/Needle.Tests.dll" "--TestCaseFilter:$filter" -- "${options[@]}"
