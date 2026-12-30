using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using Xunit;

namespace Needle.Tests;

public sealed unsafe class GrammarTests : IDisposable
{
    const string Tools = """
    [{"name":"setLight","description":"d","parameters":{"type":"object","properties":{
        "roomName":{"type":"string","maxLength":6},
        "mode":{"type":"string","enum":["on","off","dim"]},
        "level":{"type":"integer"},
        "tags":{"type":"array","items":{"type":"string","maxLength":3},"maxItems":2},
        "opts":{"type":"object","properties":{"fade":{"type":"boolean"},"ratio":{"type":"number"}},"required":["fade"]},
        "note":{"type":["string","null"],"maxLength":4}},
        "required":["roomName","mode"]}},
     {"name":"ping","description":"d","parameters":{"type":"object","properties":{}}}]
    """;

    readonly Model model;

    public GrammarTests()
    {
        Assets.Require();
        model = Model.Open(Assets.Model);
    }

    public void Dispose() => model.Dispose();

    [Fact]
    public void ToolsAreNormalisedAndAliased()
    {
        var set = new ToolSet(Tools);
        Assert.Equal("set_light", set.Tools[0].GetString("name"));
        Assert.Equal("setLight", set.OriginalName("set_light"));
        Assert.Equal("roomName", set.OriginalProperty("set_light", "room_name"));
        Assert.Contains("\"room_name\"", set.Render());
    }

    [Fact]
    public void RandomWalksThroughTheMaskAlwaysYieldValidCalls()
    {
        var set = new ToolSet(Tools);
        using var grammar = new Grammar(set.Tools);
        using var tokenizer = new Tokenizer(model);
        using var trie = new TokenTrie(tokenizer, model.VocabSize);
        var random = new Random(11);
        var mask = new uint[trie.Words];
        var scratch = new byte[256];
        var completed = 0;
        var names = new HashSet<string>();
        for (var run = 0; run < 150; run++)
        {
            var state = Grammar.Start(grammar.Program);
            var text = new List<byte>();
            for (var step = 0; step < 400 && !Grammar.Complete(state); step++)
            {
                fixed (uint* m = mask) trie.Allow(grammar.Program, state, m);
                var allowed = new List<int>();
                for (var id = 0; id < model.VocabSize; id++) if ((mask[id / 32] >> (id % 32) & 1) != 0) allowed.Add(id);
                Assert.True(allowed.Count > 0, $"dead state after: {Encoding.UTF8.GetString(text.ToArray())} (depth {state.Depth})");
                var pick = allowed[random.Next(allowed.Count)];
                int length;
                fixed (byte* p = scratch) length = tokenizer.ConstraintBytes(pick, p);
                for (var i = 0; i < length; i++)
                {
                    Assert.True(Grammar.Advance(grammar.Program, &state, scratch[i]));
                    text.Add(scratch[i]);
                }
            }
            if (!Grammar.Complete(state)) continue;
            completed++;
            var json = JsonValue.Parse(Encoding.UTF8.GetString(text.ToArray()));
            Assert.Equal(JsonKind.Array, json.Kind);
            foreach (var call in json.Items)
            {
                var name = call.GetString("name")!;
                names.Add(name);
                Assert.Contains(name, new[] { "set_light", "ping" });
                var args = call.Get("arguments")!;
                Assert.Equal(JsonKind.Object, args.Kind);
                if (name == "ping") Assert.Empty(args.Members);
                else
                {
                    var keys = args.Members.Select(m => m.Key).ToList();
                    Assert.Equal(keys.Count, keys.Distinct().Count());
                    Assert.Contains("room_name", keys);
                    Assert.Contains("mode", keys);
                    Assert.All(keys, k => Assert.Contains(k, new[] { "room_name", "mode", "level", "tags", "opts", "note" }));
                    Assert.Contains(args.Get("mode")!.Text, new[] { "on", "off", "dim" });
                    if (args.Get("level") is { } level) Assert.Equal(JsonKind.Number, level.Kind);
                    if (args.Get("opts") is { } opts) Assert.NotNull(opts.Get("fade"));
                    if (args.Get("tags") is { } tags) Assert.InRange(tags.Items.Count, 0, 2);
                }
            }
        }
        Assert.True(completed > 40, $"only {completed} walks completed");
        Assert.Equal(2, names.Count);
    }

    [Fact]
    public void ExactCallsAreAcceptedAndNearMissesRejected()
    {
        var set = new ToolSet(Tools);
        using var grammar = new Grammar(set.Tools);
        bool Accepts(string text)
        {
            var state = Grammar.Start(grammar.Program);
            foreach (var b in Encoding.UTF8.GetBytes(text)) if (!Grammar.Advance(grammar.Program, &state, b)) return false;
            return Grammar.Complete(state);
        }
        Assert.True(Accepts("[]"));
        Assert.True(Accepts("[{\"name\":\"ping\",\"arguments\":{}}]"));
        Assert.True(Accepts("[{\"name\":\"set_light\",\"arguments\":{\"room_name\":\"den\",\"mode\":\"dim\",\"level\":-3,\"opts\":{\"fade\":true,\"ratio\":1.5e2},\"note\":null}},{\"name\":\"ping\",\"arguments\":{}}]"));
        Assert.False(Accepts("[{\"name\":\"nope\",\"arguments\":{}}]"));
        Assert.False(Accepts("[{\"name\":\"set_light\",\"arguments\":{\"room_name\":\"den\"}}]"));
        Assert.False(Accepts("[{\"name\":\"set_light\",\"arguments\":{\"mode\":\"loud\",\"room_name\":\"x\"}}]"));
        Assert.False(Accepts("[{\"name\":\"set_light\",\"arguments\":{\"room_name\":\"toolongname\",\"mode\":\"on\"}}]"));
        Assert.False(Accepts("[{\"name\":\"ping\",\"arguments\":{\"x\":1}}]"));
        Assert.False(Accepts("[{\"name\": \"ping\"}]"));
    }
}

public sealed unsafe class SchemaLimitsGrammarTests
{
    static string Tool(string schema) => "[{\"name\":\"pick\",\"parameters\":" + schema + "}]";

    static string Properties(int count) =>
        "{\"type\":\"object\",\"properties\":{" +
        string.Join(",", Enumerable.Range(0, count).Select(i => "\"p" + i + "\":{\"type\":\"string\"}")) +
        "},\"required\":[\"p0\",\"p" + (count - 1) + "\"]}";

    static string Value(string schema) =>
        "{\"type\":\"object\",\"properties\":{\"p0\":" + schema + "},\"required\":[\"p0\"]}";

    static string Branches(int count) =>
        "[" + string.Join(",", Enumerable.Range(0, count).Select(i => "{\"const\":\"v" + i.ToString("00") + "\"}")) + "]";

    static string Union(string keyword, int count) => "{\"" + keyword + "\":" + Branches(count) + "}";

    static bool Accepts(string schema, string arguments)
    {
        var tools = new ToolSet(Tool(schema));
        using var grammar = new Grammar(tools.Tools);
        var state = Grammar.Start(grammar.Program);
        foreach (var b in Encoding.UTF8.GetBytes("[{\"name\":\"pick\",\"arguments\":" + arguments + "}]"))
            if (!Grammar.Advance(grammar.Program, &state, b)) return false;
        return Grammar.Complete(state);
    }

    static void Reject(string schema, string limit)
    {
        var ex = Assert.Throws<NotSupportedException>(() =>
        {
            var tools = new ToolSet(Tool(schema));
            using var grammar = new Grammar(tools.Tools);
        });
        Assert.Contains(limit, ex.Message);
    }

    [Theory]
    [InlineData("anyOf")]
    [InlineData("oneOf")]
    public void UnionLimitIsEnforcedAtEverySupportedDepth(string keyword)
    {
        Assert.True(Accepts(Value(Union(keyword, 16)), "{\"p0\":\"v15\"}"));
        Assert.False(Accepts(Value(Union(keyword, 16)), "{\"p0\":false}"));
        Reject(Value(Union(keyword, 17)), "16");
        Reject(Value("{\"type\":\"array\",\"items\":" + Union(keyword, 17) + "}"), "16");
    }

    [Fact]
    public void ObjectLimitPreservesRequiredBitThirtyOne()
    {
        var schema = Properties(32);
        Assert.True(Accepts(schema, "{\"p0\":\"a\",\"p31\":\"b\"}"));
        Assert.False(Accepts(schema, "{}"));
        Assert.False(Accepts(schema, "{\"p0\":\"a\"}"));
        Assert.False(Accepts(schema, "{\"p0\":false,\"p31\":\"b\"}"));
        Reject(Properties(33), "32");
        Reject(Value(Properties(33)), "32");
    }

    [Fact]
    public void UnselectedUnionCannotBypassTheLimit()
    {
        Reject(Value("{\"anyOf\":[{\"type\":\"string\"}],\"oneOf\":" + Branches(17) + "}"), "16");
    }

    [Fact]
    public void RootPropertiesKeepPrecedenceOverSupportedUnion()
    {
        var p32 = Properties(32).TrimEnd('}');
        var schema = p32 + ",\"anyOf\":" + Branches(16) + "}";
        Assert.True(Accepts(schema, "{\"p0\":\"a\",\"p31\":\"b\"}"));
        Assert.False(Accepts(schema, "{}"));
        Reject(p32 + ",\"oneOf\":" + Branches(17) + "}", "16");
    }

    [Theory]
    [InlineData(1, 1, "\\ud83d\\ude00", 1)]
    [InlineData(1, 1, "\U0001F600", 1)]
    [InlineData(1, 1, "\\u00e9", 1)]
    [InlineData(1, 1, "x", 1)]
    [InlineData(2, 2, "a\\ud83d\\ude00", 2)]
    [InlineData(2, 2, "a\U0001F600", 2)]
    [InlineData(2, 2, "\\ud83d\\ude00a", 2)]
    [InlineData(2, 2, "\\ud83d\\ude00\\ud83d\\ude00", 2)]
    [InlineData(2, 2, "\U0001F600\U0001F600", 2)]
    [InlineData(1, 1, "\\ud83d\\ude00a", 2)]
    [InlineData(1, 1, "\U0001F600a", 2)]
    [InlineData(1, 1, "a\\u00e9", 2)]
    [InlineData(1, 1, "a\\n", 2)]
    [InlineData(1, 1, "", 0)]
    [InlineData(2, 2, "\\ud83d\\ude00", 1)]
    public void StringLengthCountsDecodedUnicodeScalars(int min, int max, string jsonStringBody, int expectedScalars)
    {
        var arguments = "{\"p0\":\"" + jsonStringBody + "\"}";
        using var parsed = System.Text.Json.JsonDocument.Parse(arguments);
        var value = parsed.RootElement.GetProperty("p0").GetString()!;
        var scalars = 0;
        foreach (var rune in value.EnumerateRunes()) scalars++;
        Assert.Equal(expectedScalars, scalars);
        var schema = Value("{\"type\":\"string\",\"minLength\":" + min + ",\"maxLength\":" + max + "}");
        Assert.Equal(min <= scalars && scalars <= max, Accepts(schema, arguments));
    }

    [Theory]
    [InlineData(1, "", true)]
    [InlineData(1, "\\", true)]
    [InlineData(1, "a", false)]
    [InlineData(1, "\\u", true)]
    [InlineData(1, "\\n", false)]
    [InlineData(1, "\\\"", false)]
    [InlineData(1, "\\uD", true)]
    [InlineData(1, "\\ud", true)]
    [InlineData(1, "\\u0", false)]
    [InlineData(1, "\\ue", false)]
    [InlineData(1, "\\uDc", true)]
    [InlineData(1, "\\uDF", true)]
    [InlineData(1, "\\udb", false)]
    [InlineData(1, "\\ud0", false)]
    [InlineData(1, "\\udc0", true)]
    [InlineData(1, "\\uDc00", true)]
    [InlineData(2, "\\n", true)]
    [InlineData(2, "\\u0041", true)]
    [InlineData(1, "\"", true)]
    public void AtLengthLimitPendingSurrogateOnlyAllowsFeasibleEscapePrefixes(int max, string suffix, bool expected)
    {
        var schema = Value("{\"type\":\"string\",\"maxLength\":" + max + "}");
        var tools = new ToolSet(Tool(schema));
        using var grammar = new Grammar(tools.Tools);
        var state = Grammar.Start(grammar.Program);
        foreach (var b in Encoding.UTF8.GetBytes("[{\"name\":\"pick\",\"arguments\":{\"p0\":\"\\ud83d"))
            Assert.True(Grammar.Advance(grammar.Program, &state, b));
        var accepted = true;
        foreach (var b in Encoding.UTF8.GetBytes(suffix))
        {
            if (Grammar.Advance(grammar.Program, &state, b)) continue;
            accepted = false;
            break;
        }
        Assert.Equal(expected, accepted);
    }

    [Fact]
    public void UnconstrainedObjectsKeepExistingBehavior()
    {
        Assert.True(Accepts(Value("{\"type\":\"object\"}"), "{\"p0\":{\"ordinary\":false}}"));
        Assert.True(Accepts("{\"type\":\"object\"}", "{}"));
        Assert.False(Accepts("{\"type\":\"object\"}", "{\"x\":false}"));
    }
}
