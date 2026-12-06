using System;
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
