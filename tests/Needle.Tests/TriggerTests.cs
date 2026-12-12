using System;
using System.IO;
using System.Linq;
using System.Runtime.Loader;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Xunit;

namespace Needle.Tests;

[CollectionDefinition(nameof(TriggerTests), DisableParallelization = true)]
public sealed class TriggerTestCollection;

[Collection(nameof(TriggerTests))]
public sealed unsafe class TriggerTests
{
    const string Tools = """
[{"name":"toggle_light","description":"Turn a light on or off.","triggers":["\\b(turn|switch)\\b.*\\b(on|off)\\b"],"parameters":{"type":"object","properties":{"on":{"type":"boolean"}},"required":["on"]}},
 {"name":"set_alarm","description":"Set an alarm.","parameters":{"type":"object","properties":{"time":{"type":"string"}},"required":["time"]}}]
""";

    static bool Accepts(Grammar grammar, ulong route, string text)
    {
        var state = Grammar.Start(grammar.Program, route);
        foreach (var b in Encoding.UTF8.GetBytes(text))
            if (!Grammar.Advance(grammar.Program, &state, b)) return false;
        return Grammar.Complete(state);
    }

    [Fact]
    public void TriggerMatchesCaseInsensitively()
    {
        var set = new ToolSet(Tools);
        var triggers = Triggers.Compile(set, Tools, 256)!;
        Assert.Equal(1UL, triggers.Match("Please SWITCH the porch light ON"u8));
        Assert.Equal(0UL, triggers.Match("wake me at 7"u8));
    }

    [Fact]
    public void NoTriggersMeansNothingToCompile() =>
        Assert.Null(Triggers.Compile(new ToolSet(Tools.Replace("\"triggers\":[\"\\\\b(turn|switch)\\\\b.*\\\\b(on|off)\\\\b\"],", "")), Tools.Replace("\"triggers\"", "\"x\""), 256));

    [Fact]
    public void WarmNetstandardTriggerAllocatesNothing()
    {
        using var context = new TriggerLoadContext();
        AssertWarmMatchAllocatesNothing(CreateMatcher(Tools, context));
    }

    [Fact]
    public void WarmNet10TriggerAllocatesNothing() =>
        AssertWarmMatchAllocatesNothing(CreateMatcher(Tools));

    delegate ulong MatchTrigger(ReadOnlySpan<byte> input);

    static void AssertWarmMatchAllocatesNothing(MatchTrigger match)
    {
        for (var i = 0; i < 1000; i++)
        {
            Assert.Equal(1UL, match("Please SWITCH the porch light ON"u8));
            Assert.Equal(0UL, match("wake me at 7"u8));
        }
        Assert.True(GC.TryStartNoGCRegion(1024 * 1024), "Could not reserve a no-GC region for the trigger allocation check.");
        long allocated;
        var matching = 0UL;
        var missing = 0UL;
        try
        {
            var before = GC.GetAllocatedBytesForCurrentThread();
            for (var i = 0; i < 10_000; i++)
            {
                matching += match("Please SWITCH the porch light ON"u8);
                missing += match("wake me at 7"u8);
            }
            allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        }
        finally
        {
            GC.EndNoGCRegion();
        }
        if (allocated != 0) ReportWarmMatchAllocation(match, allocated);
        Assert.Equal(0L, allocated);
        Assert.Equal(10_000UL, matching);
        Assert.Equal(0UL, missing);
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    static void ReportWarmMatchAllocation(MatchTrigger match, long allocated)
    {
        try
        {
            var target = match.Target;
            var patterns = target?.GetType().GetField("patterns", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
                ?.GetValue(target) as Array;
            var pattern = patterns is { Length: 1 } ? patterns.GetValue(0) : null;
            var route = pattern?.GetType().GetProperty("Nfa")?.GetValue(pattern) is not null ? "nfa"
                : pattern?.GetType().GetProperty("Fallback")?.GetValue(pattern) is not null ? "fallback" : "unknown";
            var targetFramework = System.Reflection.CustomAttributeExtensions.GetCustomAttribute<System.Runtime.Versioning.TargetFrameworkAttribute>(
                match.Method.Module.Assembly)?.FrameworkName switch
            {
                ".NETCoreApp,Version=v10.0" => "net10.0",
                ".NETStandard,Version=v2.1" => "netstandard2.1",
                _ => "unknown",
            };
            Console.Error.WriteLine($"trigger-allocation bytes={allocated} target={targetFramework} route={route} runtime={Environment.Version} " +
                $"threadPool={System.Threading.Thread.CurrentThread.IsThreadPoolThread} syncContext={System.Threading.SynchronizationContext.Current is not null}");
        }
        catch (Exception) { }
    }

    static MatchTrigger CreateMatcher(string tools, TriggerLoadContext? context = null)
    {
        if (context == null) return Triggers.Compile(new ToolSet(tools), tools, 256)!.Match;
        var path = Path.Combine(AppContext.BaseDirectory, "netstandard2.1", "Needle.Inference.dll");
        var assembly = context.Assemblies.SingleOrDefault() ?? context.LoadFromAssemblyPath(path);
        var set = Activator.CreateInstance(assembly.GetType("Needle.ToolSet", throwOnError: true)!, tools);
        var triggers = assembly.GetType("Needle.Triggers", throwOnError: true)!;
        var matcher = triggers.GetMethod("Compile")!.Invoke(null, [set, tools, 256]);
        return triggers.GetMethod("Match")!.CreateDelegate<MatchTrigger>(matcher);
    }

    sealed class TriggerLoadContext() : AssemblyLoadContext("Needle netstandard2.1 trigger tests", isCollectible: true), IDisposable
    {
        public void Dispose() => Unload();
    }

    [Fact]
    public void CommonTriggersRouteLikeRegexOnBothTargets()
    {
        var patterns = new[]
        {
            @"\b(turn|switch)\b.*\b(on|off)\b", "^switch the light on$", "^weather in Lagos$",
            "^don't turn on the kitchen light$", @"\A(?:a|[^a-c]){1,3}\d*?\z", @"\b\w+\B",
            @"\A\p{Lu}+[\d\s]{0,2}\Z", @"\bΣ\b", @"\b[kİſ]\B", @"(?:[]]||(?:a?)*)+$",
            @"^\x41\u00E9\cA?$", @"[\b\]\\]+", @"^(?:(?:ab|a){2,}|a{0})$", @"(?:^a?)*b",
            @"^.$", @"^..$", @"\A[^\u0000]{1,3}\z", @"[\t-\r]", @"\s", @"\S", @"\d", @"\W",
        };
        var inputs = new[]
        {
            "Please SWITCH the porch light ON", "switch the light on", "weather in Lagos",
            "don't turn on the kitchen light", "switches off", "switch\non", "weather in Lagos\n",
            "", "a", "ab", "bab", "aaab", "AA42", "ZΔ９", "a\r\n", "K\u200C", "ς", "Σ", "σ",
            "é", "e\u0301", "AÉ\u0001", "]\\\b", "\0", "İ", "ı", "ſ", "😀", "a😀", "\uFFFD", " a\t ",
        };

        var characterSets = new TriggerNfa.CharacterSets();
        foreach (var pattern in patterns) Assert.NotNull(TriggerNfa.TryCompile(pattern, characterSets));

        var tools = MakeTools(patterns);
        var fallback = MakeTools(Array.ConvertAll(patterns, pattern => "(?=)" + pattern));
        using var context = new TriggerLoadContext();
        var matchers = new[]
        {
            CreateMatcher(tools), CreateMatcher(fallback),
            CreateMatcher(tools, context), CreateMatcher(fallback, context),
        };
        foreach (var input in inputs)
        {
            var expected = 0UL;
            for (var i = 0; i < patterns.Length; i++)
            {
                if (Regex.IsMatch(input, patterns[i], Triggers.Options)) expected |= 1UL << i;
            }
            var utf8 = Encoding.UTF8.GetBytes(input);
            foreach (var match in matchers) Assert.Equal(expected, match(utf8));
        }
    }

    [Fact]
    public void RandomizedCommonTriggersRouteLikeRegex()
    {
        var random = new Random(6013);
        string[] atoms = ["a", "b", "K", "Σ", ".", "[a-c]", "[^b]", @"\w", @"\d", @"\b", @"\B"];
        string[] repeats = ["", "?", "+?", "*", "{0}", "{2}", "{1,3}", "{2,}?"];
        string[] alphabet = ["a", "B", "c", "K", "Σ", "ς", "1", " ", "\n", "_", "\u200D", "😀"];
        var characterSets = new TriggerNfa.CharacterSets();
        for (var round = 0; round < 32; round++)
        {
            var patterns = new string[16];
            var regexes = new Regex[patterns.Length];
            for (var i = 0; i < patterns.Length; i++)
            {
                var left = atoms[random.Next(atoms.Length)];
                var right = atoms[random.Next(atoms.Length)];
                var middle = atoms[random.Next(atoms.Length)];
                var group = random.Next(2) == 0 ? $"(?:{left}{right}|{middle})" : $"({left}|{right}{middle})";
                patterns[i] = (random.Next(2) == 0 ? "^" : "") + group + repeats[random.Next(repeats.Length)] +
                    atoms[random.Next(atoms.Length)] + (random.Next(2) == 0 ? "$" : "");
                regexes[i] = new Regex(patterns[i], Triggers.Options);
                Assert.NotNull(TriggerNfa.TryCompile(patterns[i], characterSets));
            }
            var match = CreateMatcher(MakeTools(patterns));
            var fallback = CreateMatcher(MakeTools(Array.ConvertAll(patterns, pattern => "(?=)" + pattern)));
            for (var sample = 0; sample < 48; sample++)
            {
                var input = new StringBuilder();
                var length = random.Next(18);
                for (var i = 0; i < length; i++) input.Append(alphabet[random.Next(alphabet.Length)]);
                var text = input.ToString();
                var expected = 0UL;
                for (var i = 0; i < regexes.Length; i++)
                {
                    if (regexes[i].IsMatch(text)) expected |= 1UL << i;
                }
                var utf8 = Encoding.UTF8.GetBytes(text);
                Assert.Equal(expected, fallback(utf8));
                Assert.Equal(expected, match(utf8));
            }
        }
    }

    [Fact]
    public void UnsupportedAndOverBudgetPatternsKeepRegexRouting()
    {
        string[] patterns = [@"^([a-z]+) \1$", @"(?<=turn )on", @"(?-i:^UP$)", @"^[a-z-[aeiou]]+$", "^a{600}$", "(", @"(a+)+(?=z)z"];
        var characterSets = new TriggerNfa.CharacterSets();
        foreach (var pattern in patterns) Assert.Null(TriggerNfa.TryCompile(pattern, characterSets));
        var tools = MakeTools(patterns);
        var match = Triggers.Compile(new ToolSet(tools), tools, 1024)!;
        Assert.Equal(1UL, match.Match("Go GO"u8));
        Assert.Equal(2UL, match.Match("turn on"u8));
        Assert.Equal(4UL, match.Match("UP"u8));
        Assert.Equal(8UL, match.Match("bcdf"u8));
        Assert.Equal(16UL, match.Match(Encoding.UTF8.GetBytes(new string('a', 600))));
        Assert.Equal(0UL, match.Match(Encoding.UTF8.GetBytes(new string('a', 600) + "!")));
        Assert.Equal(0UL, match.Match("up"u8));
    }

    static string MakeTools(string[] patterns) => JsonSerializer.Serialize(patterns.Select((pattern, index) =>
        new { name = $"tool_{index}", triggers = new[] { pattern }, parameters = new { type = "object" } }));

    [Fact]
    public void BatchedQueriesHonorTheTriggerForEachLane()
    {
        using var model = Model.Open(Assets.Model);
        const string query = "switch the light on";
        const string rules = """
[{"name":"toggle_light","parameters":{"type":"object","properties":{}},"first":["^switch the light on$"]},
 {"name":"set_alarm","parameters":{"type":"object","properties":{}},"second":["^switch the light on$"]}]
""";
        using var batch = new BatchedSession(model, new NeedleOptions { Repair = false, RefuseBelow = 1f }, 2);
        batch.Open(rules.Replace("\"first\"", "\"triggers\""));
        batch.Open(rules.Replace("\"second\"", "\"triggers\""));

        var replies = batch.Complete([query, query]);
        Assert.Equal("toggle_light", replies[0].FunctionCalls[0].Name);
        Assert.Equal("set_alarm", replies[1].FunctionCalls[0].Name);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void TypedTriggerHonorsTheCallTokenBudget(bool jumpForward, bool promptLookup)
    {
        using var model = Model.Open(Assets.Model);
        var tools = File.ReadAllText(Assets.Tools).Replace("\"name\":\"get_weather\",", "\"name\":\"get_weather\",\"triggers\":[\"^weather in Lagos$\"],");
        using var session = new NeedleSession(model, tools, new NeedleOptions
        {
            ReasoningBudget = 0, FrameBudget = FrameBudget.FromTokens(1), JumpForward = jumpForward, PromptLookup = promptLookup,
        });
        var sink = new GameSink();
        var reply = session.Complete("weather in Lagos"u8, new GameCommand[4].AsSpan(), ref sink);
        Assert.Equal(ReplyStatus.Failed, reply.Status);
        Assert.Equal(FailureReason.FrameBudgetExceeded, reply.Failure);
        Assert.Equal(1, reply.DecodeTokens);
        Assert.Equal(0, reply.CallCount);
    }

    [Fact]
    public void RoutedGrammarRequiresACallToTheTriggeredTool()
    {
        var set = new ToolSet(Tools);
        using var grammar = new Grammar(set.Tools);
        Assert.True(Accepts(grammar, 0, "[]"));
        Assert.False(Accepts(grammar, 1, "[]"));
        Assert.False(Accepts(grammar, 1, """[{"name":"set_alarm","arguments":{"time":"7"}}]"""));
        Assert.True(Accepts(grammar, 1, """[{"name":"toggle_light","arguments":{"on":true}},{"name":"set_alarm","arguments":{"time":"7"}}]"""));
    }
}
