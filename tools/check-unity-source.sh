#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tools/sync-unity.sh --check
source_dir=unity/com.needle.inference/Runtime/Inference
if [[ -n "${UNITY_DATA:-}" ]]; then
    sdk="$UNITY_DATA/DotNetSdk"
else
    sdk="${DOTNET_ROOT:-$(dirname "$(realpath "$(command -v dotnet)")")}"
fi
compiler=$(find "$sdk/sdk" -path '*/10.*/Roslyn/bincore/csc.dll' | sort -V | tail -1)
refs=$(find "$sdk/packs/Microsoft.NETCore.App.Ref" -path '*/ref/net10.0' | sort -V | tail -1)
if [[ ! -f "$compiler" || ! -d "$refs" ]]; then
    echo "Missing .NET 10 compiler or reference assemblies in $sdk" >&2
    exit 1
fi
mkdir -p out/unity-source
rsp=out/unity-source/references.rsp
for ref in "$refs"/*.dll; do
    echo "-r:\"$ref\""
done > "$rsp"
lifecycle=()
if [[ -n "${UNITY_DATA:-}" ]]; then
    analyzers=("$UNITY_DATA"/Tools/BuildPipeline/Unity.Analyzers/*.dll)
    if [[ ! -f "${analyzers[0]}" ]]; then
        echo "Missing Unity analyzers in $UNITY_DATA" >&2
        exit 1
    fi
    echo "Using ${#analyzers[@]} Unity analyzers from $UNITY_DATA"
    for analyzer in "${analyzers[@]}"; do
        echo "-analyzer:\"$analyzer\""
    done >> "$rsp"
    printf '%s\n' 'is_global = true' \
        'build_property.UnityEnableLongAutoStaticsCleanupUsageAnalysis = true' \
        'build_property.UnityEnableAutoStaticsCleanupAnalysis = true' > out/unity-source/lifecycle.globalconfig
    printf '%s' "$PWD/unity/NeedleDemo" > out/unity-source/Needle.Inference.UnityAdditionalFile.txt
    lifecycle=(-analyzerconfig:out/unity-source/lifecycle.globalconfig
        -additionalfile:out/unity-source/Needle.Inference.UnityAdditionalFile.txt
        -define:UNITY_AUTOSTATICS_CLEANUP_ANALYSIS_ENABLED)
    echo 'internal static class LifecycleProbe { internal static int Value = 1; }' > out/unity-source/lifecycle-probe.cs
    if "$sdk/dotnet" "$compiler" -nologo -noconfig -nostdlib -warnaserror -target:library \
        "@$rsp" "${lifecycle[@]}" -define:UNITY_EDITOR,ENABLE_CORECLR,NET \
        -out:out/unity-source/Needle.Inference.dll out/unity-source/lifecycle-probe.cs \
        > out/unity-source/lifecycle-probe.log 2>&1; then
        echo "Unity accepted a static without a lifecycle policy" >&2
        exit 1
    fi
    for code in UAL0010 UAL0013; do
        grep -q "error $code:" out/unity-source/lifecycle-probe.log || {
            cat out/unity-source/lifecycle-probe.log >&2
            echo "Unity lifecycle analyzer did not report $code" >&2
            exit 1
        }
    done
    echo "Verified lifecycle analysis with UAL0010 and UAL0013"
    scripting="$UNITY_DATA/Managed/Bootstrap/Unity.Scripting.dll"
    if [[ ! -f "$scripting" ]]; then
        echo "Missing Unity lifecycle assembly: $scripting" >&2
        exit 1
    fi
    cat > out/unity-source/friend.cs <<'EOF'
using Unity.Scripting.LifecycleManagement;

internal static class BurstFriend
{
    [NoAutoStaticsCleanup]
    internal static readonly object Gate = new object();

    internal static nint Nearest => Needle.Kernels.QuantizeInt8Nearest;
}
EOF
else
    echo "SDK-only compilation. Unity lifecycle analyzers require UNITY_DATA."
fi
sources=out/unity-source/sources.rsp
find "$source_dir" -name '*.cs' | LC_ALL=C sort > "$sources"
for backend in UNITY_EDITOR ENABLE_IL2CPP; do
    symbols=$backend
    if [[ "$backend" == UNITY_EDITOR ]]; then
        symbols="UNITY_EDITOR,ENABLE_CORECLR,DEBUG"
    fi
    mkdir -p "out/unity-source/$backend"
    "$sdk/dotnet" "$compiler" -nologo -noconfig -nostdlib -unsafe -optimize -warnaserror -target:library \
        -langversion:9 "${lifecycle[@]}" "@$source_dir/csc.rsp" "@$rsp" "@$sources" \
        "-define:UNITY_5_3_OR_NEWER,NET,NET6_0_OR_GREATER,NET7_0_OR_GREATER,NET8_0_OR_GREATER,NET9_0_OR_GREATER,NET10_0_OR_GREATER,$symbols" \
        "-out:out/unity-source/$backend/Needle.Inference.dll"
    echo "compiled $backend"
    if [[ -n "${UNITY_DATA:-}" ]]; then
        output="out/unity-source/$backend"
        "$sdk/dotnet" "$compiler" -nologo -noconfig -nostdlib -warnaserror -target:library \
            -langversion:9 "@$rsp" -r:"$scripting" -r:"$output/Needle.Inference.dll" \
            "${lifecycle[@]}" "-define:UNITY_5_3_OR_NEWER,NET,$symbols" \
            -out:"$output/Needle.Kernels.Burst.dll" out/unity-source/friend.cs
        echo "verified $backend friend access with Unity.Scripting"
    fi
done
