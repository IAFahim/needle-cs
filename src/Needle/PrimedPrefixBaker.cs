using System.Diagnostics;
using System.IO;

namespace Needle;

internal static class PrimedPrefixBaker
{
    internal static (int Tokens, int BytesWritten, double BuildMs, double RestoreMs, string? ValidationError) Bake(
        string modelPath, string toolsJson, string outputPath, NeedleOptions options, bool includeModelOpenInBuildTime)
    {
        var build = new Stopwatch();
        if (includeModelOpenInBuildTime) build.Start();
        using var model = Model.Open(modelPath);
        build.Start();

        int tokens;
        byte[] bytes;
        using (var session = new NeedleSession(model, toolsJson, options))
        {
            build.Stop();
            tokens = session.ContextUsed;
            bytes = session.ExportPrimedPrefix();
        }
        File.WriteAllBytes(outputPath, bytes);

        var restore = Stopwatch.StartNew();
        using var revived = new NeedleSession(model, toolsJson, bytes, options);
        restore.Stop();
        var restoredTokens = revived.ContextUsed;
        var validationError = restoredTokens == tokens
            ? null
            : $"primed prefix mismatch: baked {tokens} tokens, restored {restoredTokens}";
        return (tokens, bytes.Length, build.Elapsed.TotalMilliseconds, restore.Elapsed.TotalMilliseconds, validationError);
    }
}
