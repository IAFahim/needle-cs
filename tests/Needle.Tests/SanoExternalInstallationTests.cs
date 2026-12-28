using System;
using System.IO;
using Xunit;

namespace Needle.Tests;

public sealed class SanoExternalInstallationTests
{
    // Test syntax without making Windows filesystem claims on a Linux runner.
    [Theory]
    [InlineData("C:\\voice", true, true)]
    [InlineData("D:/data/a/", true, true)]
    [InlineData("C:\\", true, true)]
    [InlineData("C:voice", true, false)]
    [InlineData("\\voice", true, false)]
    [InlineData("/voice", true, false)]
    [InlineData("C:", true, false)]
    [InlineData("1:\\data", true, false)]
    [InlineData("\\\\server\\share\\voice", true, false)]
    [InlineData("\\\\?\\C:\\voice", true, false)]
    [InlineData("\\\\.\\C:\\voice", true, false)]
    [InlineData("C:\\voice\\..\\data", true, false)]
    [InlineData("C:\\voice\\.", true, false)]
    [InlineData("C:\\voice.\\data", true, false)]
    [InlineData("C:\\voice \\data", true, false)]
    [InlineData("C:\\PROJEC~1\\Assets", true, false)]
    [InlineData("C:\\data:stream", true, false)]
    [InlineData("/home/voice", false, true)]
    [InlineData("/home/voice/", false, true)]
    [InlineData("/", false, true)]
    [InlineData("home/voice", false, false)]
    [InlineData("C:\\voice", false, false)]
    [InlineData("/home/voice/../data", false, false)]
    [InlineData("/home/voice/.", false, false)]
    [InlineData("//server/share/voice", false, false)]
    [InlineData(null, false, false)]
    public void OrdinaryAbsoluteSyntax(string? path, bool windows, bool accepted) =>
        Assert.Equal(accepted, SanoExternalInstallation.IsOrdinaryAbsolutePath(path, windows));

    public sealed class LinuxLinkFactAttribute : FactAttribute
    {
        public LinuxLinkFactAttribute()
        {
            if (!OperatingSystem.IsLinux())
                Skip = "This fixture creates actual Linux symbolic links; Windows reparse-point and Unity tests need their own runner.";
        }
    }

    [LinuxLinkFact]
    public void BothInstallationRolesRejectLinkedComponentsAndNamedFiles()
    {
        string root = Directory.CreateTempSubdirectory("needle-sano-path-").FullName;
        try
        {
            string project = Path.Combine(root, "project");
            string assets = Path.Combine(project, "Assets");
            string streaming = Path.Combine(assets, "StreamingAssets");
            string packages = Path.Combine(project, "Packages");
            string external = Path.Combine(root, "external");
            string good = Path.Combine(external, "good");
            string sibling = Path.Combine(project, "Assets-more");
            string nested = Path.Combine(streaming, "nested");
            foreach (string path in new[] { nested, packages, good, sibling }) Directory.CreateDirectory(path);

            string alias = Path.Combine(external, "linked");
            string broken = Path.Combine(external, "broken");
            Directory.CreateSymbolicLink(alias, streaming);
            Directory.CreateSymbolicLink(broken, Path.Combine(root, "missing-target"));
            string linkedProject = Path.Combine(root, "linked-project");
            Directory.CreateSymbolicLink(linkedProject, project);
            string playerData = Path.Combine(root, "player", "Game_Data");
            Directory.CreateDirectory(playerData); // No Packages directory in a built player.

            Verify(SanoExternalInstallation.ValidatePackDirectory,
                new[] { "meta.json", "front_q8.bin", "nano_q8_meta.h", "dsp_decoder.npz" });
            Verify(SanoExternalInstallation.ValidatePronunciationDirectory,
                new[] { "us_gold.json", "us_silver.json", "oov_small_en_us.npz", "oov_table_en_us.npz" });

            void Verify(Func<string?, string, string> guard, string[] names)
            {
                Assert.Equal(good, guard(good, assets));
                Assert.Equal(good, guard(good + "/", assets + "/"));
                Assert.Equal(sibling, guard(sibling, assets));
                Assert.Equal(good, guard(good, playerData));
                foreach (string path in new[] { assets, streaming, packages, alias, Path.Combine(alias, "nested"), broken,
                    Path.Combine(broken, "..", "good"), Path.Combine(good, "..", "good"), Path.Combine(good, "."),
                    Path.GetPathRoot(root)!, "relative", " " })
                    Assert.ThrowsAny<ArgumentException>(() => guard(path, assets));
                Assert.ThrowsAny<ArgumentException>(() => guard(null, assets));
                Assert.ThrowsAny<ArgumentException>(() => guard(good, Path.Combine(linkedProject, "Assets")));
                Assert.Throws<DirectoryNotFoundException>(() => guard(Path.Combine(root, "missing"), assets));

                // Check every actual required filename, for both linked live
                // and dangling leaf entries, while all directories are ordinary.
                foreach (string name in names)
                {
                    string target = Path.Combine(streaming, name);
                    string leaf = Path.Combine(good, name);
                    File.WriteAllText(target, "neutral fixture");
                    File.CreateSymbolicLink(leaf, target);
                    Assert.ThrowsAny<ArgumentException>(() => guard(good, assets));
                    File.Delete(target);
                    Assert.ThrowsAny<ArgumentException>(() => guard(good, assets));
                    File.Delete(leaf);
                    File.WriteAllText(leaf, "ordinary");
                    Assert.Equal(good, guard(good, assets));
                    File.Delete(leaf);
                }
            }
        }
        finally { Directory.Delete(root, recursive: true); }
    }
}
