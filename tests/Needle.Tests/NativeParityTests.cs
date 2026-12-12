using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Needle.Cli;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

public sealed class NativeParityTests : IDisposable
{
    const string FixedDate = "date: 2026-10-26 Mon 09:41";
    const int MaxNewTokens = 256;

    readonly Model model;
    readonly ITestOutputHelper output;
    readonly NativeEngine? native;

    public NativeParityTests(ITestOutputHelper output)
    {
        this.output = output;
        Assets.Require();
        model = Model.Open(Assets.Model);
        native = NativeEngine.TryLoad(Assets.Root);
    }

    public void Dispose()
    {
        native?.Dispose();
        model.Dispose();
    }

    bool Ready()
    {
        if (native != null) return true;
        output.WriteLine($"native parity skipped: no upstream wheel in {Path.Combine(Assets.Root, "ref/hf/wheel")}");
        return false;
    }

    static bool IsScalar => Tiers.Active == CpuTier.Scalar;

    [Fact]
    public void PrefixMatchesNativeOnEqualSystems()
    {
        if (!Ready()) return;
        foreach (var system in new[] { "", FixedDate })
        {
            var expected = native!.Init(system, File.ReadAllText(Assets.Tools));
            using var session = new NeedleSession(model, File.ReadAllText(Assets.Tools),
                new NeedleOptions { Threads = 4, AutoDate = false, System = system });
            output.WriteLine($"system={(system == "" ? "<empty>" : system)} native={expected} managed={session.ContextUsed}");
            Assert.Equal(expected, session.ContextUsed);
        }
    }

    static readonly (string Query, string System)[] KnifeEdge = new[]
    {
        ("give Lyra 3 potions", ""),
        ("give Lyra 3 potions", FixedDate),
        ("attack the watchtower near the river", ""),
        ("attack the watchtower near the river", FixedDate),
    };

    [Fact]
    public void CallsAndConfidenceMatchNativeOnEqualPrefixes()
    {
        if (!Ready()) return;
        var sets = new[]
        {
            new PromptSet("golden", File.ReadAllText(Assets.Tools), BenchPrompts.Golden),
            new PromptSet("game", BenchPrompts.GameToolsJson, BenchPrompts.Game),
        };
        var deltas = new List<(double Delta, string Query, bool Forked)>();
        foreach (var system in new[] { "", FixedDate })
        {
            foreach (var set in sets)
            {
                using (var primed = Fresh(set.ToolsJson, system, 4, 64)) Assert.Equal(native!.Init(system, set.ToolsJson), primed.ContextUsed);
                foreach (var query in set.Queries)
                {
                    if (KnifeEdge.Contains((query, system))) { output.WriteLine($"tie case, see KnifeEdgeTiesStayInsideTheTieAndAreRepeatable: {query} [{system}]"); continue; }
                    var expected = native.Complete(query, MaxNewTokens);
                    using var session = Fresh(set.ToolsJson, system, 4, 64);
                    var actual = session.Complete(query);
                    Report(query, system, expected, actual);
                    if (expected.CallNames != actual.CallNames())
                    {
                        var boundary = new NeedleOptions().RefuseBelow;
                        var oneRefused = expected.CallNames == "" || actual.CallNames() == "";
                        Assert.True(oneRefused && Math.Abs((actual.Confidence ?? 1) - boundary) <= (IsScalar ? 0.3 : 0.1),
                            $"'{query}' [{system}]: native '{expected.CallNames}' vs managed '{actual.CallNames()}' at confidence {actual.Confidence}");
                        continue;
                    }
                    Assert.True(TermsEqual(expected.CallArguments, actual.CallArguments()), $"args differ: native {expected.CallArguments} managed {actual.CallArguments()}");
                    deltas.Add((Math.Abs((actual.Confidence ?? double.NaN) - (expected.Confidence ?? 0)), query, expected.Reasoning != actual.Reasoning));
                    Assert.InRange(actual.DecodeConfidence ?? double.NaN, actual.HeadConfidence ?? 1, 1.0);
                }
            }
        }
        AssertConfidenceAgreement(deltas);
    }

    static void AssertConfidenceAgreement(List<(double Delta, string Query, bool Forked)> deltas)
    {
        var sorted = deltas.Select(d => d.Delta).OrderBy(d => d).ToArray();
        foreach (var (delta, query, forked) in deltas)
            Assert.True(delta <= (forked ? 0.30 : 0.13), $"confidence moved {delta:F4} on '{query}'{(forked ? " after the reasoning forked" : "")}");
        Assert.True(sorted[sorted.Length / 2] <= 0.02, $"median confidence delta {sorted[sorted.Length / 2]:F4}");
    }

    [Fact]
    public void KnifeEdgeTiesStayInsideTheTieAndAreRepeatable()
    {
        if (!Ready()) return;
        var tools = BenchPrompts.GameToolsJson;
        foreach (var system in new[] { "", FixedDate })
        {
            native!.Init(system, tools);
            var lyra = native.Complete("give Lyra 3 potions", MaxNewTokens);
            output.WriteLine($"native give Lyra [{system}] -> {lyra.CallNames}");
            Assert.Contains(lyra.CallNames, GiveOrSayOrRefusal);
            var managed = new[] { 4, 4, 1 }.Select(threads =>
            {
                using var session = Fresh(tools, system, threads, 64);
                return Intent(session.Complete("give Lyra 3 potions"));
            }).ToArray();
            Assert.All(managed, name => Assert.Contains(name, GiveOrSay));
            Assert.Equal(managed[0], managed[1]);
        }
        foreach (var system in new[] { "", FixedDate })
        {
            native!.Init(system, tools);
            var watchtower = native.Complete("attack the watchtower near the river", MaxNewTokens);
            output.WriteLine($"native watchtower [{system}] -> {watchtower.CallNames} at {watchtower.Confidence}");
            Assert.Contains(watchtower.CallNames, AttackOrRefusal);
            foreach (var threads in new[] { 4, 1 })
            {
                using var session = Fresh(tools, system, threads, 64);
                var reply = session.Complete("attack the watchtower near the river");
                output.WriteLine($"managed watchtower [{system}] t={threads} -> {reply.CallNames()} at {reply.Confidence}");
                Assert.Contains(reply.CallNames(), AttackOrRefusal);
                if (reply.CallNames() == "") Assert.All(reply.SuppressedCalls.CallNames().Split(','), name => Assert.Equal("attack", name));
            }
        }
    }

    static string Intent(CallResult result) => result.CallNames() is { Length: > 0 } names ? names : result.SuppressedCalls.CallNames();

    static readonly string[] GiveOrSay = { "give_item", "say" };
    static readonly string[] GiveOrSayOrRefusal = { "give_item", "say", "" };
    static readonly string[] AttackOrRefusal = { "attack", "" };

    NeedleSession Fresh(string toolsJson, string system, int threads, int retrievalTopK) =>
        new(model, toolsJson, new NeedleOptions { Threads = threads, AutoDate = false, System = system, RetrievalTopK = retrievalTopK });

    [Fact]
    public void LongContextStaysCloseToNative()
    {
        if (!Ready()) return;
        const string system = FixedDate;
        var tools = File.ReadAllText(Assets.Tools);
        native!.Init(system, tools);
        using var session = new NeedleSession(model, tools,
            new NeedleOptions { Threads = 4, AutoDate = false, System = system, Context = 2048 });
        var turn = new[] { "set a timer for 5 minutes", "what's it like in Lagos right now?", "play music by Miles Davis", "set a timer for 3 minutes" };
        var index = 0;
        var drift = 0.0;
        var forked = false;
        while (session.ContextUsed < 1500 && index < 64)
        {
            var query = turn[index % turn.Length];
            var expected = native.Continue(query, MaxNewTokens);
            var actual = session.Complete(query);
            if (expected.Reasoning != actual.Reasoning) forked = true;
            var bound = forked ? 0.30 : 0.15;
            drift += Math.Abs((actual.Confidence ?? double.NaN) - (expected.Confidence ?? 0));
            output.WriteLine($"tokens~{session.ContextUsed} q={query} native={expected.Confidence:F4} managed={actual.Confidence:F4} head={actual.HeadConfidence:F4} calls={actual.CallNames()}");
            Assert.Equal(expected.CallNames, actual.CallNames());
            var actualArguments = actual.CallArguments();
            Assert.True(TermsEqual(expected.CallArguments, actualArguments),
                $"'{query}': native {expected.CallArguments} vs managed {actualArguments}");
            Assert.InRange(actual.Confidence ?? double.NaN, (expected.Confidence ?? 0) - bound, (expected.Confidence ?? 0) + bound);
            index++;
        }
        output.WriteLine($"reached {session.ContextUsed} context tokens in {index} turns, mean confidence drift {drift / Math.Max(1, index):F4}");
        Assert.True(drift / Math.Max(1, index) <= 0.10, $"mean confidence drift {drift / Math.Max(1, index):F4}");
        Assert.True(session.ContextUsed >= 1500, $"only reached {session.ContextUsed} tokens");
    }

    void Report(string query, string system, NativeResult expected, CallResult actual)
    {
        output.WriteLine($"q={query} sys={(system == "" ? "<empty>" : system)}");
        output.WriteLine($"  native conf={expected.Confidence} calls={expected.CallNames} reasoning={expected.Reasoning}");
        output.WriteLine($"  managed conf={actual.Confidence} head={actual.HeadConfidence} decode={actual.DecodeConfidence} calls={actual.CallNames()} reasoning={actual.Reasoning}");
    }

    static bool TermsEqual(string left, string right)
    {
        var a = left.Length == 0 ? new string[0] : left.Split(';');
        var b = right.Length == 0 ? new string[0] : right.Split(';');
        if (a.Length != b.Length) return false;
        for (var i = 0; i < a.Length; i++)
        {
            using var x = JsonDocument.Parse(a[i]);
            using var y = JsonDocument.Parse(b[i]);
            if (!ValueEqual(x.RootElement, y.RootElement)) return false;
        }
        return true;
    }

    static bool ValueEqual(JsonElement x, JsonElement y)
    {
        if (x.ValueKind != y.ValueKind)
            return x.ValueKind == JsonValueKind.Number && y.ValueKind == JsonValueKind.Number && NumberEqual(x, y);
        return x.ValueKind switch
        {
            JsonValueKind.Number => NumberEqual(x, y),
            JsonValueKind.String => x.GetString() == y.GetString(),
            JsonValueKind.True or JsonValueKind.False or JsonValueKind.Null => true,
            JsonValueKind.Array => x.GetArrayLength() == y.GetArrayLength() && SequenceEqual(x.EnumerateArray(), y.EnumerateArray()),
            _ => ObjectEqual(x, y),
        };
    }

    static bool NumberEqual(JsonElement x, JsonElement y) =>
        Math.Abs(x.GetDouble() - y.GetDouble()) <= 1e-6 * Math.Max(1, Math.Abs(y.GetDouble()));

    static bool SequenceEqual(JsonElement.ArrayEnumerator x, JsonElement.ArrayEnumerator y)
    {
        while (true)
        {
            var nx = x.MoveNext();
            var ny = y.MoveNext();
            if (!nx && !ny) return true;
            if (nx != ny || !ValueEqual(x.Current, y.Current)) return false;
        }
    }

    static bool ObjectEqual(JsonElement x, JsonElement y)
    {
        var count = 0;
        foreach (var property in x.EnumerateObject())
        {
            count++;
            if (!y.TryGetProperty(property.Name, out var other) || !ValueEqual(property.Value, other)) return false;
        }
        foreach (var _ in y.EnumerateObject()) count--;
        return count == 0;
    }

    sealed record NativeResult(string CallNames, string CallArguments, string Reasoning, double? Confidence);

    sealed class NativeEngine : IDisposable
    {
        unsafe delegate int LoadDelegate(byte* cact, ulong n);
        unsafe delegate int InitDelegate(byte* system, byte* tools, byte* index);
        unsafe delegate int CompleteDelegate(byte* input, float* pcm, int samples, int maxNew, byte* @out, int capacity);
        delegate void ResetDelegate();

        readonly IntPtr handle;
        readonly LoadDelegate load;
        readonly InitDelegate init;
        readonly CompleteDelegate complete;
        readonly ResetDelegate reset;
        readonly byte[] cact;
        readonly byte[] output = new byte[1 << 16];

        NativeEngine(IntPtr handle, string library)
        {
            this.handle = handle;
            load = Proc<LoadDelegate>("needle_load");
            init = Proc<InitDelegate>("needle_init");
            complete = Proc<CompleteDelegate>("needle_complete");
            reset = Proc<ResetDelegate>("needle_reset");
            cact = File.ReadAllBytes(Path.Combine(Assets.Root, "ref/hf/needle3.cact"));
            unsafe
            {
                fixed (byte* data = cact)
                    if (load(data, (ulong)cact.Length) < 0) throw new InvalidOperationException($"{library} refused {cact.Length} model bytes");
            }
        }

        T Proc<T>(string name) where T : Delegate =>
            Marshal.GetDelegateForFunctionPointer<T>(NativeLibrary.GetExport(handle, name));

        static string NativeLibraryName() =>
            RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "needle3.dll"
            : RuntimeInformation.IsOSPlatform(OSPlatform.OSX) ? "libneedle3.dylib"
            : "libneedle3.so";

        public static NativeEngine? TryLoad(string root)
        {
            try
            {
                return Load(root);
            }
            catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException)
            {
                return null;
            }
        }

        static NativeEngine? Load(string root)
        {
            var name = NativeLibraryName();
            var wheelDir = Path.Combine(root, "ref/hf/wheel");
            string? library = File.Exists(Path.Combine(wheelDir, name)) ? Path.Combine(wheelDir, name) : null;
            if (library == null)
            {
                var wheel = Directory.Exists(wheelDir) ? Directory.GetFiles(wheelDir, "*.whl").FirstOrDefault() : null;
                if (wheel == null) return null;
                using var archive = ZipFile.OpenRead(wheel);
                var entry = archive.Entries.FirstOrDefault(e => e.Name == name);
                if (entry == null) return null;
                var target = Path.Combine(Path.GetTempPath(), "needle-cs-native", name);
                if (!File.Exists(target))
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                    entry.ExtractToFile(target);
                }
                library = target;
            }
            return new NativeEngine(NativeLibrary.Load(library), library);
        }

        public unsafe int Init(string system, string toolsJson)
        {
            var systemBytes = Encoding.UTF8.GetBytes(system + "\0");
            var toolsBytes = Encoding.UTF8.GetBytes(toolsJson + "\0");
            fixed (byte* s = systemBytes, t = toolsBytes)
                return init(s, t, null);
        }

        public unsafe NativeResult Complete(string query, int maxNewTokens)
        {
            reset();
            return Run(query, maxNewTokens);
        }

        public unsafe NativeResult Continue(string query, int maxNewTokens) => Run(query, maxNewTokens);

        unsafe NativeResult Run(string query, int maxNewTokens)
        {
            var queryBytes = Encoding.UTF8.GetBytes(query + "\0");
            int status;
            fixed (byte* q = queryBytes, o = output)
                status = complete(q, null, 0, maxNewTokens, o, output.Length);
            if (status < 0) throw new InvalidOperationException($"native failed on {query}: {Encoding.UTF8.GetString(output, 0, Array.IndexOf(output, (byte)0))}");
            using var document = JsonDocument.Parse(Encoding.UTF8.GetString(output, 0, Array.IndexOf(output, (byte)0)));
            var root = document.RootElement;
            var calls = root.TryGetProperty("function_calls", out var list) ? list.EnumerateArray().ToArray() : Array.Empty<JsonElement>();
            return new NativeResult(
                string.Join(",", calls.Select(c => c.GetProperty("name").GetString())),
                string.Join(";", calls.Select(c => JsonSerializer.Serialize(c.GetProperty("arguments")))),
                root.TryGetProperty("reasoning", out var reasoning) ? reasoning.GetString() ?? "" : "",
                root.TryGetProperty("confidence", out var confidence) && confidence.ValueKind == JsonValueKind.Number ? confidence.GetDouble() : null);
        }

        public void Dispose() => NativeLibrary.Free(handle);
    }
}

internal static class NativeParityCalls
{
    internal static string CallNames(this CallResult result) => result.FunctionCalls.CallNames();
    internal static string CallNames(this System.Collections.Generic.IEnumerable<FunctionCall> calls) => string.Join(",", calls.Select(c => c.Name));
    internal static string CallArguments(this CallResult result) =>
        string.Join(";", result.FunctionCalls.Select(c => JsonSerializer.Serialize(JsonDocument.Parse(c.ArgumentsJson).RootElement)));
}
