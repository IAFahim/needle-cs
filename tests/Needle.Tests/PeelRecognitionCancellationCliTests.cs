#if NEEDLE_EXPERIMENTAL_PEEL_RECOGNITION
using System;
using System.IO;
using System.Reflection;
using System.Threading;
using Xunit;

namespace Needle.Tests;

public sealed class PeelRecognitionCancellationCliTests
{
    [Fact]
    public void OptInCliCancellationExits130WithoutModelOrAudioAccessOrResult()
    {
        string config = typeof(PeelRecognitionCancellationCliTests).Assembly.GetCustomAttribute<AssemblyConfigurationAttribute>()!.Configuration;
        string dll = Path.Combine(Assets.Root, "src", "Needle.Cli", "bin", config, "net10.0", "needle.dll");
        var method = Assembly.LoadFrom(dll).GetType("Needle.Cli.PeelRecognize", true)!
            .GetMethod("Run", BindingFlags.Static | BindingFlags.NonPublic, binder: null,
                [typeof(string[]), typeof(TextWriter), typeof(TextWriter), typeof(CancellationToken)], modifiers: null)!;
        var run = method.CreateDelegate<Func<string[], TextWriter, TextWriter, CancellationToken, int>>();
        string absent = Path.Combine(Path.GetTempPath(), "peel-absent-" + Guid.NewGuid().ToString("N"));
        string[] args = [absent, Path.Combine(absent, "input.f32"), "--pcm-f32le"];
        using var stdout = new StringWriter();
        using var stderr = new StringWriter();
        Assert.Equal(130, run(args, stdout, stderr, new CancellationToken(true)));
        Assert.Empty(stdout.ToString());
        Assert.Equal("peel-recognize: canceled" + Environment.NewLine, stderr.ToString());
        Assert.False(Directory.Exists(absent));
        stderr.GetStringBuilder().Clear();
        Assert.Equal(1, run(args, stdout, stderr, default));
        Assert.Empty(stdout.ToString());
        Assert.DoesNotContain("canceled", stderr.ToString());
    }
}
#endif
