using System;
using System.Buffers.Binary;
using System.IO;
using Needle.Tests.Bughunt;
using Xunit;

namespace Needle.Tests;

public sealed class BakedPrefixSnapshotTests : IDisposable
{
    const string ToolsJson = """[{"name":"go","parameters":{"type":"object","properties":{}}}]""";

    readonly DirectoryInfo directory = Directory.CreateTempSubdirectory("needle-prefix-");
    readonly string modelPath;
    readonly string outputPath;

    public BakedPrefixSnapshotTests()
    {
        modelPath = Path.Combine(directory.FullName, "model.cact");
        outputPath = Path.Combine(directory.FullName, "model.prefix");
        var tokenizer = SyntheticCact.TokenizerBlob(
            (1, "<unk>"), (2, "<pad>"), (2, "</s>"), (2, "<s>"),
            (3, "<|im_start|>"), (3, "<|im_end|>"), (3, "<think>"), (3, "</think>"),
            (0, "\n"), (0, "a"), (3, "<tool_call>"), (3, "</tool_call>"));
        var cact = new SyntheticCact(vocab: 12);
        cact.Header[13] = 256;
        cact.Header[26] = 1;
        cact.Header[27] = 2;
        File.WriteAllBytes(modelPath, cact.WithMinimalWeights(tokenizer).Build());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BakeWritesTheLegacyBytesAndRestoresTheirTokenCount(bool editor)
    {
        var options = editor
            ? new NeedleOptions { Context = 192, System = "", Threading = ThreadPolicy.Game.WithThreads(2) }
            : new NeedleOptions { Context = 128, System = "Take orders.", Threads = 2, MaxReasoningTokens = 12, MaxCallTokens = 48 };
        using var model = Model.Open(modelPath);
        using var legacy = new NeedleSession(model, ToolsJson, options);
        var expectedBytes = legacy.ExportPrimedPrefix();

        var result = PrimedPrefixBaker.Bake(modelPath, ToolsJson, outputPath, options, includeModelOpenInBuildTime: editor);
        var actualBytes = File.ReadAllBytes(outputPath);
        Assert.Null(result.ValidationError);
        Assert.Equal(legacy.ContextUsed, result.Tokens);
        Assert.Equal(expectedBytes.Length, result.BytesWritten);
        Assert.Equal(expectedBytes, actualBytes);

        using var restored = new NeedleSession(model, ToolsJson, actualBytes, options);
        Assert.Equal(result.Tokens, restored.ContextUsed);
        Assert.Equal(expectedBytes, restored.ExportPrimedPrefix());
    }

    [Fact]
    public void SnapshotRejectsDifferentWeightsWithTheSameGeometry()
    {
        using var original = Model.Open(modelPath);
        using var session = new NeedleSession(original, ToolsJson);
        var snapshot = session.ExportPrimedPrefix();

        var weights = File.ReadAllBytes(modelPath);
        var codebookBytes = BinaryPrimitives.ReadInt32LittleEndian(weights.AsSpan(8)) * sizeof(float);
        var embeddingRecord = ModelInfo.HeaderBytes + codebookBytes;
        var embeddingOffset = (int)BinaryPrimitives.ReadInt64LittleEndian(weights.AsSpan(embeddingRecord + 20));
        weights[embeddingOffset] ^= 1;
        using var different = Model.FromBytes(weights);
        Assert.Equal(original.Info.HiddenSize, different.Info.HiddenSize);
        Assert.Equal(original.VocabSize, different.VocabSize);
        var error = Assert.Throws<ArgumentException>(() => new NeedleSession(different, ToolsJson, snapshot));
        Assert.Contains("different model", error.Message);
    }

    [Fact]
    public void VersionOneSnapshotAsksTheCallerToRebake()
    {
        using var model = Model.Open(modelPath);
        using var session = new NeedleSession(model, ToolsJson);
        var snapshot = session.ExportPrimedPrefix();
        BinaryPrimitives.WriteInt32LittleEndian(snapshot.AsSpan(sizeof(int)), 1);
        var error = Assert.Throws<ArgumentException>(() => new NeedleSession(model, ToolsJson, snapshot));
        Assert.Contains("rebake", error.Message);
    }

    [Fact]
    public void ExplicitEmptySnapshotIsRejectedBySessionAndHost()
    {
        using var model = Model.Open(modelPath);
        var error = Assert.Throws<ArgumentException>(() => new NeedleSession(model, ToolsJson, ReadOnlySpan<byte>.Empty));
        Assert.Contains("primed prefix", error.Message);

        File.WriteAllBytes(outputPath, Array.Empty<byte>());
        using var host = new NeedleHost();
        Assert.Throws<ArgumentException>(() => host.Start(new HostOptions
        {
            ModelPath = modelPath, ToolsJson = ToolsJson, PrimedPrefixPath = outputPath,
        }));
    }

    [Fact]
    public void PrefillFailurePreservesTheErrorAndExistingOutput()
    {
        var options = new NeedleOptions { Context = 1 };
        byte[] original = [1, 2, 3];
        File.WriteAllBytes(outputPath, original);
        using var model = Model.Open(modelPath);
        var expected = Assert.Throws<InvalidOperationException>(() => new NeedleSession(model, ToolsJson, options));

        var actual = Assert.Throws<InvalidOperationException>(() =>
            PrimedPrefixBaker.Bake(modelPath, ToolsJson, outputPath, options, includeModelOpenInBuildTime: false));

        Assert.Equal("context capacity exceeded", expected.Message);
        Assert.Equal(expected.Message, actual.Message);
        Assert.Equal(original, File.ReadAllBytes(outputPath));
    }

    public void Dispose() => directory.Delete(recursive: true);
}
