#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tools/check-unity-source.sh
editor="$PWD/out/unity-source/UNITY_EDITOR"
portable="$PWD/out/unity-source/ENABLE_IL2CPP"
dotnet build tests/Needle.Tests -c Release -p:NeedlePackageAssembly="$editor/Needle.Inference.dll"
tests="$editor/tests/net10.0"
cmp "$editor/Needle.Inference.dll" "$tests/Needle.Inference.dll"
echo "Kernel tier on this runner"
dotnet src/Needle.Cli/bin/Release/net10.0/needle.dll cpu
results="$PWD/out/unity-source/TestResults"
options=(RunConfiguration.TreatNoTestsAsError=true xUnit.ParallelizeTestCollections=false)
failed=0

run_host() {
    local name=$1 assembly=$2 filter=$3
    echo "Package tests: $name"
    dotnet vstest "$assembly" "--TestCaseFilter:$filter" "--ResultsDirectory:$results/$name" \
        "--Logger:trx;LogFileName=$name.trx" '--Blame:CollectHangDump;TestTimeout=1500s;HangDumpType=full' \
        -- "${options[@]}" || failed=1
}

allocation_tests=(
    Needle.Tests.TriggerTests.WarmNet10TriggerAllocatesNothing
    Needle.Tests.TriggerTests.WarmNetstandardTriggerAllocatesNothing
    Needle.Tests.Bughunt.UpstreamBughuntTests.TokenizerHandlesCapacityBoundaryAndMalformedUtf8WithoutAllocating
)
common=""
for test in "${allocation_tests[@]}"; do
    common+="${common:+&}FullyQualifiedName!=$test"
done
run_host coreclr "$tests/Needle.Tests.dll" "$common"
for test in "${allocation_tests[@]}"; do
    DOTNET_gcConcurrent=0 run_host "${test##*.}" "$tests/Needle.Tests.dll" "FullyQualifiedName=$test"
done
echo "IL2CPP symbols on the managed test runner: model and portable kernels"
portable_cases=(
    SchemaLimitsGrammarTests
    ArgAttributeTests.ExplicitSignedMapCoordinatesRemainGrounded
    ArgAttributeTests.OrdinaryIdentifierHyphensDoNotBecomeNegativeNumericSigns
    ArgAttributeTests.AnAppendedTurnKeepsSignedNumberSeparateFromPreamble
    GroundingGateTests
    CallRestorerTestsLiteralAliases
    ParityTests
    ChunkParityTests
    BatchedDecodeTests.EngineBatchMatchesSingleFeed
    SessionTests
    ArgAttributeTests.ManagedCallJson
    KernelTests.HadamardIsOrthonormalAndSelfInverse
    KernelTests.FakeA8SnapsToTheInt8Grid
    WavTestsEmptyInput
    RealFftSizeKernelTests
    MesmTestsPlx3Validation
    SpeechKernelTests.RealFftMatchesTheDefinition
    TranscriberSpeechTestsOutputLimit
    TranscriberSpeechTestsInputLimit
    VoiceResultJsonTests
    SpeechSynthesisTestsChotuCapacityBounds
    SpeechSynthesisTestsStreamingTextBoundary
    SpeechSynthesisTests.FinitePositiveVoiceWeightsPreserveTheNormalizedBlend
    SpeechSynthesisTestsUnknownWordPolicy
    SpeechSynthesisTestsMissingStreamLexicon
    ServiceTests.RestartReleasesOldResourcesAndFailedOpenKeepsCurrent
    ServiceTests.FailedSessionInitializationReleasesNewModelAndKeepsWorkingPair
    SpeechRestartServiceTests.RestartDisposesThePreviousSpeechPairAndFailedOpenKeepsCurrent
    SpeechRestartServiceTests.FailedSpeechInitializationReleasesNewModelAndKeepsTheWorkingPair
    AgentPostTests.SupersedingCompletedPostCannotExposeStaleAnswerOrEvents
    TurnStreamTests.PostedTurnsReportProgressAndMatchAsking
    TurnStreamTests.EventViewsGoStaleWithTheNextTurn
    MesmTestsAttentionGeometry
    MesmTestsAcousticGeometry
    MesmTestsTrunkGeometry
    MesmTestsRotaryProjectionGeometry
    MesmTestsTensorNames
)
filter=""
for name in "${portable_cases[@]}"; do
    filter+="${filter:+|}FullyQualifiedName~Needle.Tests.$name"
done
probe=$(mktemp -d "$portable/tests.XXXXXXXX")
trap 'rm -rf "$probe"' EXIT
cp -R "$tests/." "$probe/"
cp "$portable/Needle.Inference.dll" "$probe/"
run_host portable "$probe/Needle.Tests.dll" "$filter"
exit "$failed"
