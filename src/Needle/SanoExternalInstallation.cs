using System;
using System.IO;

namespace Needle;

/// <summary>
/// The Unity example accepts ordinary local installation paths only. This
/// guard rejects existing symlinks and reparse points before opening the
/// installation; it is not an operating-system sandbox or a race-free check.
/// </summary>
public static class SanoExternalInstallation
{
    static readonly string[] PackFiles = { "meta.json", "front_q8.bin", "nano_q8_meta.h", "dsp_decoder.npz" };
    static readonly string[] PronunciationFiles = { "us_gold.json", "us_silver.json", "oov_small_en_us.npz", "oov_table_en_us.npz" };

    public static string ValidatePackDirectory(string? path, string unityDataPath)
        => ValidateExternalDirectory(path, unityDataPath, "Sano pack", PackFiles);

    public static string ValidatePronunciationDirectory(string? path, string unityDataPath)
        => ValidateExternalDirectory(path, unityDataPath, "Sano pronunciation", PronunciationFiles);

    internal static string ValidateExternalDirectory(string? supplied, string unityDataPath, string label, string[] files)
    {
        string path = FullDirectory(supplied, label);
        string assets = FullDirectory(unityDataPath, "Unity data");
        string? project = Path.GetDirectoryName(assets);
        if (project == null) throw new ArgumentException("Unity data must not be a filesystem root.");
        string packages = Path.Combine(project, "Packages");

        // Check the protected roots as well: a linked project/Assets/Packages
        // cannot establish an unambiguous ordinary-path exclusion.
        RequireDirectoryTree(assets, "Unity data");
        CheckDirectory(packages, "Unity Packages", optional: true);
        if (Within(path, assets) || Within(path, packages))
            throw new ArgumentException(label + " must not be inside Unity Assets or Packages.");

        if (path == Path.GetPathRoot(path))
            throw new ArgumentException(label + " must not be a filesystem root.");
        RequireDirectoryTree(path, label);

        // Only the selected installation's known files will be opened. Reject
        // linked leaves (including dangling links) as well as linked directories.
        // The existing pack reader remains responsible for missing-file and
        // exact-content checks.
        foreach (string name in files)
        {
            string file = Path.Combine(path, name);
            string parent = Path.GetDirectoryName(file)!;
            if (!string.Equals(parent, path, StringComparison.OrdinalIgnoreCase)) RequireDirectoryTree(parent, label);
            FileAttributes? attrs = Attributes(file);
            if (attrs.HasValue) RejectReparse(file, attrs.Value, label);
        }
        return path;
    }

    static string FullDirectory(string? path, string label)
    {
        if (!IsOrdinaryAbsolutePath(path, Path.DirectorySeparatorChar == '\\'))
            throw new ArgumentException(label + " requires an ordinary absolute local directory without dot segments or path aliases.");
        string full = Path.GetFullPath(path!);
        // Preserve the separator of a filesystem root; for all other paths
        // normalize a trailing separator before containment comparison.
        return full.Length == Path.GetPathRoot(full)!.Length
            ? full : full.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
    }

    // Test the syntax before GetFullPath: drive-relative/root-relative paths,
    // Windows device/UNC/short-name paths and dot segments cannot be normalized
    // into a different path before its components are inspected.
    internal static bool IsOrdinaryAbsolutePath(string? path, bool windows)
    {
        if (string.IsNullOrWhiteSpace(path) || path!.IndexOf('\0') >= 0) return false;
        int start;
        if (windows)
        {
            if (path.Length < 3 || !((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z'))
                || path[1] != ':' || (path[2] != '\\' && path[2] != '/')) return false;
            start = 3;
        }
        else
        {
            if (path[0] != '/' || (path.Length > 1 && path[1] == '/')) return false;
            start = 1;
        }

        foreach (string part in path.Substring(start).Split(windows ? new[] { '\\', '/' } : new[] { '/' },
            StringSplitOptions.RemoveEmptyEntries))
        {
            if (part == "." || part == "..") return false;
            if (!windows) continue;
            char last = part[part.Length - 1];
            if (last == '.' || last == ' ') return false;
            foreach (char c in part)
                if (c < 32 || c == ':' || c == '~' || c == '<' || c == '>' || c == '"' || c == '|' || c == '?' || c == '*')
                    return false;
        }
        return true;
    }

    static bool Within(string path, string root) =>
        string.Equals(path, root, StringComparison.OrdinalIgnoreCase) ||
        path.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);

    static void RequireDirectoryTree(string full, string label)
    {
        string current = Path.GetPathRoot(full)!;
        CheckDirectory(current, label);
        foreach (string part in full.Substring(current.Length).Split(
            new[] { Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar }, StringSplitOptions.RemoveEmptyEntries))
        {
            current = Path.Combine(current, part);
            // Inspect each entry before descending through it.
            CheckDirectory(current, label);
        }
    }

    static void CheckDirectory(string directory, string label, bool optional = false)
    {
        FileAttributes? attrs = Attributes(directory);
        if (attrs.HasValue)
        {
            RejectReparse(directory, attrs.Value, label);
            if ((attrs.Value & FileAttributes.Directory) != 0) return;
        }
        else if (optional) return;
        throw new DirectoryNotFoundException(label + " not found: " + directory);
    }

    static FileAttributes? Attributes(string path)
    {
        try { return File.GetAttributes(path); }
        catch (FileNotFoundException) { return null; }
        catch (DirectoryNotFoundException) { return null; }
    }

    static void RejectReparse(string path, FileAttributes attrs, string label)
    {
        if ((attrs & FileAttributes.ReparsePoint) != 0)
            throw new ArgumentException(label + " must not use a symbolic link or reparse point: " + path);
    }
}
