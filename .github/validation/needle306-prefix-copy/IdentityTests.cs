using System;
using System.IO;
using System.Reflection;
using System.Runtime.Versioning;
using System.Security.Cryptography;
using Xunit;

[assembly: CollectionBehavior(DisableTestParallelization = true)]

namespace Needle.Tests;

public sealed class PrefixCopyIdentityTests
{
    [Fact]
    public void ActualProductAssemblyAndRuntimeArePinned()
    {
        var assembly = typeof(SpeechSynthesis).Assembly;
        string path = assembly.Location;
        Assert.False(string.IsNullOrEmpty(path));
        string framework = assembly.GetCustomAttribute<TargetFrameworkAttribute>()!.FrameworkName;
        string sha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();
        Assert.Equal(Environment.GetEnvironmentVariable("NEEDLE_VALIDATION_TFM"), framework);
        Assert.Equal(Environment.GetEnvironmentVariable("NEEDLE_VALIDATION_ASSEMBLY_SHA256"), sha);
        Assert.Equal("10.0.16", Environment.Version.ToString());
        Assert.Equal(int.MinValue, BitConverter.SingleToInt32Bits(-0f));
        Assert.False(System.Runtime.GCSettings.IsServerGC);
        Console.WriteLine($"PRODUCT tfm={framework} sha={sha} runtime={Environment.Version}");
    }
}
