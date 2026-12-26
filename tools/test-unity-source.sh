#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tools/check-unity-source.sh
dotnet build tests/Needle.Tests -c Release
tests=tests/Needle.Tests/bin/Release/net10.0
common='FullyQualifiedName~Needle.Tests.ParityTests|FullyQualifiedName~Needle.Tests.KernelTests.HadamardIsOrthonormalAndSelfInverse|FullyQualifiedName~Needle.Tests.KernelTests.FakeA8SnapsToTheInt8Grid'
simd='FullyQualifiedName~Needle.Tests.KernelTests.ExpMatchesLibmWithinSingleRounding|FullyQualifiedName~Needle.Tests.TierSelectionTests'

for backend in UNITY_EDITOR ENABLE_IL2CPP; do
    filter=$common
    if [[ "$backend" == UNITY_EDITOR ]]; then
        filter="$common|$simd"
    fi
    echo "Testing $backend"
    output=out/unity-source/$backend
    probe=$(mktemp -d "$output/tests.XXXXXXXX")
    trap 'rm -rf "$probe"' EXIT
    cp -R "$tests/." "$probe/"
    cp "$output/Needle.Inference.dll" "$probe/"
    dotnet vstest "$probe/Needle.Tests.dll" "--TestCaseFilter:$filter" -- RunConfiguration.TreatNoTestsAsError=true
    rm -rf "$probe"
    trap - EXIT
done
