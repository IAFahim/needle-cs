using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Xunit;

namespace Needle.Tests.Bughunt;

public sealed unsafe class UpstreamBughuntTests
{
    static string Tool(string name, string properties = "{}") =>
        $"{{\"name\":\"{name}\",\"description\":\"d\",\"parameters\":{{\"type\":\"object\",\"properties\":{properties}}}}}";

    static bool Accepts(Grammar grammar, string text)
    {
        var state = Grammar.Start(grammar.Program);
        foreach (var b in Encoding.UTF8.GetBytes(text))
            if (!Grammar.Advance(grammar.Program, &state, b)) return false;
        return Grammar.Complete(state);
    }

    [Fact]
    public void GrammarRejectsToolNamesThatNoToolHasWhenThereAreMoreThanSixtyFourTools()
    {
        var tools = new List<string> { Tool("ax") };
        for (var i = 1; i < 64; i++) tools.Add(Tool("c" + i));
        tools.Add(Tool("by"));
        var set = new ToolSet("[" + string.Join(",", tools) + "]");
        using var grammar = new Grammar(set.Tools);
        Assert.True(Accepts(grammar, "[{\"name\":\"by\",\"arguments\":{}}]"));
        Assert.False(Accepts(grammar, "[{\"name\":\"bx\",\"arguments\":{}}]"));
    }

    [Fact]
    public void GrammarUsesTheSelectedToolsArgumentsPastSixtyFourTools()
    {
        var tools = new List<string> { Tool("ax", "{\"n\":{\"type\":\"integer\"}}") };
        for (var i = 1; i < 64; i++) tools.Add(Tool("c" + i));
        tools.Add(Tool("bx", "{\"s\":{\"type\":\"string\"}}"));
        var set = new ToolSet("[" + string.Join(",", tools) + "]");
        using var grammar = new Grammar(set.Tools);
        Assert.True(Accepts(grammar, "[{\"name\":\"bx\",\"arguments\":{\"s\":\"hi\"}}]"));
    }

    [Fact]
    public void NestedRequiredNamesStayTheNamesOfTheNestedProperties()
    {
        var set = new ToolSet("""
            [{"name":"pick","description":"d","parameters":{"type":"object","properties":{
              "name":{"type":"string"},
              "target":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}},
              "required":["name","target"]}}]
            """);
        var target = set.Tools[0].Get("parameters")!.Get("properties")!.Get("target")!;
        var nestedKeys = target.Get("properties")!.Members.Select(m => m.Key).ToList();
        var nestedRequired = target.Get("required")!.Items.Select(i => i.Text).ToList();
        Assert.All(nestedRequired, r => Assert.Contains(r, nestedKeys));
        Assert.Equal(new[] { "name" }, nestedKeys);
    }

    [Fact]
    public void NestedRequiredIsEnforcedByTheGrammar()
    {
        var set = new ToolSet("""
            [{"name":"pick","description":"d","parameters":{"type":"object","properties":{
              "name":{"type":"string"},
              "target":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}},
              "required":["name","target"]}}]
            """);
        using var grammar = new Grammar(set.Tools);
        Assert.False(Accepts(grammar, "[{\"name\":\"pick\",\"arguments\":{\"name\":\"a\",\"target\":{}}}]"));
    }

    [Fact]
    public void RequiredListedBeforePropertiesNamesTheRightAlias()
    {
        var set = new ToolSet("""
            [{"name":"t","description":"d","parameters":{"type":"object","required":["user_id"],
              "properties":{"userId":{"type":"string"},"user_id":{"type":"integer"}}}}]
            """);
        var parameters = set.Tools[0].Get("parameters")!;
        var required = parameters.Get("required")!.Items.Single().Text;
        Assert.Equal("user_id", set.OriginalProperty("t", required));
    }

    [Fact]
    public void NestedPropertyIsRestoredToItsOwnOriginalName()
    {
        var set = new ToolSet("""
            [{"name":"t","description":"d","parameters":{"type":"object","properties":{
              "inner":{"type":"object","properties":{"user_id":{"type":"string"}}},
              "userId":{"type":"string"}}}}]
            """);
        var inner = set.Tools[0].Get("parameters")!.Get("properties")!.Get("inner")!.Get("properties")!.Members.Single().Key;
        var outer = set.Tools[0].Get("parameters")!.Get("properties")!.Members[1].Key;
        Assert.Equal("user_id", set.OriginalProperty("t", inner));
        Assert.Equal("userId", set.OriginalProperty("t", outer));
    }

    [Theory]
    [InlineData("{\"a\":trux}")]
    [InlineData("[nope]")]
    [InlineData("{\"a\":nul}")]
    [InlineData("{\"a\":\"b")]
    [InlineData("{\"a\":")]
    [InlineData("{")]
    [InlineData("[1,")]
    [InlineData("\"\\u12\"")]
    public void MalformedJsonIsAFormatException(string text)
    {
        Assert.Throws<FormatException>(() => JsonValue.Parse(text));
    }

    static byte[] SyntheticBlob(IList<(string Piece, float Score, byte Type)> pieces, bool dummyPrefix)
    {
        var bytes = new List<byte>();
        void U32(uint v) => bytes.AddRange(BitConverter.GetBytes(v));
        U32((uint)pieces.Count);
        U32(0);
        U32(1);
        U32(2);
        U32(3);
        bytes.Add(dummyPrefix ? (byte)1 : (byte)0);
        bytes.Add(1);
        bytes.Add(0);
        bytes.Add(0);
        foreach (var (piece, score, type) in pieces)
        {
            var raw = Encoding.UTF8.GetBytes(piece);
            bytes.AddRange(BitConverter.GetBytes(score));
            bytes.Add(type);
            bytes.AddRange(BitConverter.GetBytes((ushort)raw.Length));
            bytes.AddRange(raw);
        }
        return bytes.ToArray();
    }

    static Tokenizer SyntheticTokenizer(byte* blob, int length, int maxInput = 4096)
    {
        var model = (Model)RuntimeHelpers.GetUninitializedObject(typeof(Model));
        typeof(Model).GetField("TokenizerBlob", BindingFlags.Instance | BindingFlags.NonPublic)!.SetValue(model, Pointer.Box(blob, typeof(byte*)));
        typeof(Model).GetField("TokenizerLength", BindingFlags.Instance | BindingFlags.NonPublic)!.SetValue(model, (nuint)length);
        return new Tokenizer(model, maxInput);
    }

    static List<(string, float, byte)> BaseVocabulary()
    {
        var pieces = new List<(string, float, byte)> { ("<pad>", 0, 2), ("</s>", 0, 2), ("<s>", 0, 2), ("<unk>", 0, 1) };
        for (var b = 0; b < 256; b++) pieces.Add(($"<0x{b:X2}>", 0, 4));
        return pieces;
    }

    [Fact]
    public void TokenizerCompactHeapPreservesStaleCandidateAndTieRules()
    {
        var pieces = BaseVocabulary();
        foreach (var p in new[] { "a", "b", "c", "d", "x", "y", ">" }) pieces.Add((p, 0, 0));
        pieces.AddRange(new[] {
            ("ab", 9f, (byte)0), ("bc", 10f, (byte)0), ("cd", 8f, (byte)0),
            ("abc", 7f, (byte)0), ("bcd", 6f, (byte)0),
            ("xy", 5f, (byte)0), ("yx", 5f, (byte)0),
            ("<x", 0f, (byte)3), ("<x>", 0f, (byte)3)
        });
        var blob = SyntheticBlob(pieces, false);
        fixed (byte* p = blob)
        {
            using var tokenizer = SyntheticTokenizer(p, blob.Length);
            var ids = new int[64];
            var count = tokenizer.Encode("abcd<x>xyx"u8, ids, false);
            Assert.Equal(new[] { "abc", "d", "<x>", "xy", "x" },
                ids[..count].Select(tokenizer.PieceText).ToArray());
        }
    }

    [Fact]
    public void ShortPieceLookupKeepsFirstDuplicateAndDoesNotAliasAnAbsentRow()
    {
        var pieces = BaseVocabulary();
        var a = pieces.Count;
        pieces.Add(("a", 0, 0));
        pieces.Add(("a", 3, 0));
        var ab = pieces.Count;
        pieces.Add(("ab", 2, 0));
        pieces.Add(("ab", 9, 0));
        var q = pieces.Count;
        pieces.Add(("q", 0, 0));
        var blob = SyntheticBlob(pieces, false);
        fixed (byte* p = blob)
        {
            using var tokenizer = SyntheticTokenizer(p, blob.Length);
            var ids = new int[8];
            Assert.Equal(4, tokenizer.Encode("abaqa"u8, ids, false));
            Assert.Equal(new[] { ab, a, q, a }, ids[..4]);
        }
    }

    [Fact]
    public void EmptyPiecesLoadAndNeverMatchAHashedLookup()
    {
        var pieces = BaseVocabulary();
        pieces.Add(("", 5, 0));
        foreach (var c in "abc") pieces.Add((c.ToString(), 0, 0));
        pieces.Add(("ab", 0, 0));
        var abc = pieces.Count;
        pieces.Add(("abc", 1, 0));
        pieces.Add(("", 7, 0));
        var blob = SyntheticBlob(pieces, false);
        fixed (byte* p = blob)
        {
            using var tokenizer = SyntheticTokenizer(p, blob.Length);
            var ids = new int[8];
            Assert.Equal(1, tokenizer.Encode("abc"u8, ids, false));
            Assert.Equal(abc, ids[0]);
        }
    }

    [Fact]
    public void HashedPieceLookupKeepsFirstDuplicateAtEveryLengthAndComparesEveryByte()
    {
        const string text = "Zq7#kLm2vX9pR4tW8yB1nC6hJ3dF5gH0sQaE";
        var pieces = BaseVocabulary();
        foreach (var c in text) pieces.Add((c.ToString(), 0, 0));
        var first = new int[text.Length + 1];
        for (var k = 2; k <= text.Length; k++)
        {
            first[k] = pieces.Count;
            pieces.Add((text[..k], k, 0));
            pieces.Add((text[..k], 100 + k, 0));
        }
        var blob = SyntheticBlob(pieces, false);
        fixed (byte* p = blob)
        {
            using var tokenizer = SyntheticTokenizer(p, blob.Length);
            var ids = new int[64];
            for (var k = 3; k <= text.Length; k++)
            {
                Assert.Equal(1, tokenizer.Encode(Encoding.ASCII.GetBytes(text[..k]), ids, false));
                Assert.Equal(first[k], ids[0]);
            }
            foreach (var at in new[] { 2, 5, 9, 13, 20, 27, text.Length - 1 })
            {
                var changed = Encoding.ASCII.GetBytes(text);
                changed[at] = (byte)text[0];
                var count = tokenizer.Encode(changed, ids, false);
                Assert.True(count > 1);
                Assert.Equal(first[at], ids[0]);
            }
        }
    }

    [Fact]
    public void CapacitySizedRunOfOverlappingMergesKeepsEveryToken()
    {
        const int n = 65536;
        var pieces = BaseVocabulary();
        for (var size = 1; size <= 64; size *= 2)
            pieces.Add((new string('a', size), 100 - size, 0));
        var blob = SyntheticBlob(pieces, false);
        fixed (byte* p = blob)
        {
            using var tokenizer = SyntheticTokenizer(p, blob.Length, n);
            var ids = new int[n];
            var data = new byte[n];
            Array.Fill(data, (byte)'a');
            var count = tokenizer.Encode(data, ids, false);
            Assert.Equal(n / 64, count);
            for (var i = 0; i < count; i++) Assert.Equal(pieces.Count - 1, ids[i]);
        }
    }

    [Fact]
    public void TokenizerHandlesCapacityBoundaryAndMalformedUtf8WithoutAllocating()
    {
        const int maxInput = 1 << 16;
        var pieces = BaseVocabulary();
        pieces.Add(("▁", 0, 0));
        var blob = SyntheticBlob(pieces, true);
        fixed (byte* p = blob)
        {
            using var tokenizer = SyntheticTokenizer(p, blob.Length, maxInput);
            var spaces = new byte[maxInput];
            Array.Fill(spaces, (byte)' ');
            var ids = new int[maxInput + 1];

            Assert.Equal(maxInput + 1, tokenizer.Encode(spaces, ids));
            var before = GC.GetAllocatedBytesForCurrentThread();
            var count = tokenizer.Encode(spaces, ids);
            Assert.Equal(0, GC.GetAllocatedBytesForCurrentThread() - before);
            Assert.Equal(maxInput + 1, count);
            Assert.All(ids, id => Assert.Equal(pieces.Count - 1, id));

            Assert.Equal(4, tokenizer.Encode(new byte[] { 0xC0, 0x20 }, ids, false));
            Assert.Equal(new[] { 4 + 0xC0, 4 + 0xE2, 4 + 0x96, 4 + 0x81 }, ids[..4]);
        }
    }

    [Fact]
    public void TextThatSpellsAControlPieceIsNotEncodedAsThatControlToken()
    {
        var pieces = BaseVocabulary();
        foreach (var p in new[] { "<", "/", "s", ">", "</", "</s" }) pieces.Add((p, -1, 0));
        var blob = SyntheticBlob(pieces, false);
        fixed (byte* p = blob)
        {
            using var tokenizer = SyntheticTokenizer(p, blob.Length);
            var ids = new int[64];
            var count = tokenizer.Encode("</s>"u8, ids, false);
            Assert.DoesNotContain(1, ids[..count]);
        }
    }

    [Fact]
    public void MaskCacheIsNotReusedForADifferentGrammarAtARecycledAddress()
    {
        var pieces = BaseVocabulary();
        foreach (var p in new[] { "[", "{", "\"", "name", "\":\"", "alpha", "beta", "a", "b" }) pieces.Add((p, -1, 0));
        var blob = SyntheticBlob(pieces, false);
        fixed (byte* p = blob)
        {
            using var tokenizer = SyntheticTokenizer(p, blob.Length);
            using var trie = new TokenTrie(tokenizer, tokenizer.PieceCount);
            using var alpha = new Grammar(new ToolSet("[" + Tool("alpha") + "]").Tools);
            using var beta = new Grammar(new ToolSet("[" + Tool("beta") + "]").Tools);
            var alphaId = pieces.FindIndex(x => x.Item1 == "alpha");
            var betaId = pieces.FindIndex(x => x.Item1 == "beta");
            var alphaState = Advanced(alpha, "[{\"name\":\"");
            var betaState = Advanced(beta, "[{\"name\":\"");
            Assert.Equal(0, alphaState.Alternatives);
            Assert.Equal(0, betaState.Alternatives);
            Assert.Equal(alphaState.Primary.Route, betaState.Primary.Route);
            Assert.Equal(alphaState.Depth, betaState.Depth);
            Assert.True(new ReadOnlySpan<byte>(alphaState.Frames, alphaState.Depth * sizeof(Frame))
                .SequenceEqual(new ReadOnlySpan<byte>(betaState.Frames, betaState.Depth * sizeof(Frame))));
            Assert.NotEqual(alpha.Program->Serial, beta.Program->Serial);

            var recycledSlot = *alpha.Program;
            var mask = new uint[trie.Words];
            fixed (uint* m = mask)
            {
                trie.Allow(&recycledSlot, alphaState, m);
                Assert.True((mask[alphaId / 32] >> (alphaId % 32) & 1) != 0);
                Assert.False((mask[betaId / 32] >> (betaId % 32) & 1) != 0);

                recycledSlot = *beta.Program;
                trie.Allow(&recycledSlot, betaState, m);
                Assert.True((mask[betaId / 32] >> (betaId % 32) & 1) != 0, "beta must be allowed by the grammar now living at that address");
                Assert.False((mask[alphaId / 32] >> (alphaId % 32) & 1) != 0, "alpha belongs to the previous grammar");
            }
        }
    }

    [Theory]
    [InlineData(typeof(NeedleSession), "Due Date: Friday", true)]
    [InlineData(typeof(NeedleSession), "meeting date : noon", true)]
    [InlineData(typeof(NeedleSession), "ship_date: 2026-12-01 maybe", false)]
    [InlineData(typeof(NeedleSession), "order_date: friday", false)]
    [InlineData(typeof(BatchedSession), "Due Date: Friday", true)]
    [InlineData(typeof(BatchedSession), "order_date: friday", false)]
    public void AutoDatePrefixesTheFactExactlyWhenUpstreamWould(Type session, string system, bool prefixed)
    {
        var build = session.GetMethod("BuildSystem", BindingFlags.Static | BindingFlags.NonPublic)!;
        var args = build.GetParameters().Length == 2
            ? new object[] { system, true }
            : new object[] { new NeedleOptions { AutoDate = true, System = system } };
        var text = (string)build.Invoke(null, args)!;
        Assert.Equal(prefixed, text.StartsWith("date: ", StringComparison.Ordinal) && text.EndsWith("; " + system, StringComparison.Ordinal));
        if (!prefixed) Assert.Equal(system, text);
    }

    [Theory]
    [InlineData("{\"type\":[\"integer\",\"number\"]}")]
    [InlineData("{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"number\"}]}")]
    public void AnIntegerOrNumberUnionAcceptsFractions(string schema)
    {
        var set = new ToolSet("[" + Tool("t", "{\"x\":" + schema + "}") + "]");
        using var grammar = new Grammar(set.Tools);
        Assert.True(Accepts(grammar, "[{\"name\":\"t\",\"arguments\":{\"x\":7}}]"));
        Assert.True(Accepts(grammar, "[{\"name\":\"t\",\"arguments\":{\"x\":1.5}}]"));
    }

    [Theory]
    [InlineData("{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},\"required\":[\"a\"]},{\"type\":\"object\",\"properties\":{\"b\":{\"type\":\"integer\"}},\"required\":[\"b\"]}]}", "{\"b\":1}")]
    [InlineData("{\"anyOf\":[{\"enum\":[\"auto\"]},{\"type\":\"string\"}]}", "\"manual\"")]
    [InlineData("{\"anyOf\":[{\"type\":\"string\",\"minLength\":4},{\"type\":\"string\",\"maxLength\":2}]}", "\"ok\"")]
    [InlineData("{\"anyOf\":[{\"type\":\"array\",\"items\":{\"type\":\"integer\"}},{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}}]}", "[true,false]")]
    [InlineData("{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"common\":{\"type\":\"string\"},\"first\":{\"type\":\"integer\"}},\"required\":[\"common\",\"first\"]},{\"type\":\"object\",\"properties\":{\"common\":{\"type\":\"string\"},\"last\":{\"type\":\"integer\"}},\"required\":[\"common\",\"last\"]}]}", "{\"common\":\"same\",\"last\":2}")]
    public void AUnionAcceptsAValueOfItsLaterBranchThatSharesTheFirstByte(string schema, string value)
    {
        var set = new ToolSet("[" + Tool("t", "{\"x\":" + schema + "}") + "]");
        using var grammar = new Grammar(set.Tools);
        Assert.True(Accepts(grammar, "[{\"name\":\"t\",\"arguments\":{\"x\":" + value + "}}]"));
    }

    [Fact]
    public void OverlappingUnionRejectsSchemasThatExceedTheActiveCandidateLimit()
    {
        var branches = string.Join(",", Enumerable.Range(0, 6).Select(i => "{\"const\":\"choice_" + i + "\"}"));
        var groups = string.Join(",", Enumerable.Repeat("{\"anyOf\":[" + branches + "]}", 3));
        var set = new ToolSet("[" + Tool("t", "{\"x\":{\"anyOf\":[" + groups + "]}}") + "]");
        Assert.Throws<NotSupportedException>(() => new Grammar(set.Tools).Dispose());
    }

    [Fact]
    public void AnArrayUnionCannotSwitchBranchBetweenItems()
    {
        var set = new ToolSet("""
            [{"name":"t","parameters":{"type":"object","properties":{"x":{"anyOf":[
                {"type":"array","items":{"type":"integer"}},
                {"type":"array","items":{"type":"boolean"}}
            ]}}}}]
            """);
        using var grammar = new Grammar(set.Tools);
        Assert.True(Accepts(grammar, "[{\"name\":\"t\",\"arguments\":{\"x\":[1,2]}}]"));
        Assert.True(Accepts(grammar, "[{\"name\":\"t\",\"arguments\":{\"x\":[true,false]}}]"));
        Assert.False(Accepts(grammar, "[{\"name\":\"t\",\"arguments\":{\"x\":[1,false]}}]"));
    }

    [Fact]
    public void OneOfKeepsEveryBranchThatSharesTheFirstByteLikeAnyOf()
    {
        var set = new ToolSet("[" + Tool("t", "{\"x\":{\"oneOf\":[{\"enum\":[\"auto\"]},{\"type\":\"string\",\"maxLength\":6}]}}") + "]");
        using var grammar = new Grammar(set.Tools);
        Assert.Equal(2, grammar.Program->MaxPaths);
        Assert.True(Accepts(grammar, "[{\"name\":\"t\",\"arguments\":{\"x\":\"auto\"}}]"));
        Assert.True(Accepts(grammar, "[{\"name\":\"t\",\"arguments\":{\"x\":\"manual\"}}]"));
        Assert.False(Accepts(grammar, "[{\"name\":\"t\",\"arguments\":{\"x\":\"automatic\"}}]"));
        Assert.False(Accepts(grammar, "[{\"name\":\"t\",\"arguments\":{\"x\":7}}]"));
    }

    [Theory]
    [InlineData("anyOf")]
    [InlineData("oneOf")]
    public void ParametersThatAreAUnionOfObjectsAreRejectedByName(string keyword)
    {
        var set = new ToolSet("[{\"name\":\"pick\",\"parameters\":{\"" + keyword + "\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}}},{\"type\":\"object\",\"properties\":{\"b\":{\"type\":\"integer\"}}}]}}]");
        var error = Assert.Throws<NotSupportedException>(() => new Grammar(set.Tools).Dispose());
        Assert.Contains("'pick'", error.Message);
    }

    [Fact]
    public void PrecompiledTablesCountTheSameAlternativesAsTheCompiler()
    {
        var set = new ToolSet("[" + Tool("t", "{\"x\":{\"anyOf\":[{\"const\":\"a\"},{\"const\":\"b\"},{\"type\":\"string\"}]}}") + "]");
        using var grammar = new Grammar(set.Tools);
        var g = grammar.Program;
        var lengths = grammar.TableLengths;
        var loaded = GrammarLoader.Load(new ReadOnlySpan<int>(g->Nodes, lengths.Nodes), new ReadOnlySpan<int>(g->Properties, lengths.Properties),
            new ReadOnlySpan<int>(g->Literals, lengths.Literals), new ReadOnlySpan<int>(g->Unions, lengths.Unions),
            new ReadOnlySpan<int>(g->Tools, lengths.Tools), new ReadOnlySpan<byte>(g->Bytes, lengths.Bytes), g->Root, g->ToolCount);
        try
        {
            Assert.Equal(3, g->MaxPaths);
            Assert.Equal(g->MaxPaths, loaded->MaxPaths);
        }
        finally
        {
            GrammarLoader.Free(loaded);
        }
    }

    struct ByteCollector : Tools.IGrammarSink
    {
        public List<byte> Bytes;
        public void ToolSelected(int tool) { }
        public void PropertySelected(int property) { }
        public void StringByte(byte value) => Bytes.Add(value);
        public void NumberByte(byte value) { }
        public void EnumSelected(int literal) { }
        public void BoolSelected(bool value) { }
        public void NullSelected() { }
        public void ValueCompleted() { }
        public void CallCompleted() { }
    }

    [Theory]
    [InlineData("\\ud83d\\ude00", "\U0001F600")]
    [InlineData("a\\ud83d\\ude00b", "a\U0001F600b")]
    [InlineData("\\ud83dx", "\uFFFDx")]
    [InlineData("\\ude00", "\uFFFD")]
    [InlineData("\\u00e9\\n", "\u00e9\n")]
    public void TypedSinkDecodesSurrogatePairEscapesLikeTheJsonPath(string escaped, string expected)
    {
        var set = new ToolSet("[" + Tool("t", "{\"s\":{\"type\":\"string\"}}") + "]");
        using var grammar = new Grammar(set.Tools);
        var sink = new ByteCollector { Bytes = new List<byte>() };
        var state = Grammar.Start(grammar.Program);
        foreach (var b in Encoding.UTF8.GetBytes("[{\"name\":\"t\",\"arguments\":{\"s\":\"" + escaped + "\"}}]"))
            Assert.True(Grammar.Advance(grammar.Program, &state, b, ref sink));
        Assert.True(Grammar.Complete(state));
        Assert.Equal(expected, Encoding.UTF8.GetString(sink.Bytes.ToArray()));
    }

    static GrammarState Advanced(Grammar grammar, string text)
    {
        var state = Grammar.Start(grammar.Program);
        foreach (var b in Encoding.UTF8.GetBytes(text)) Assert.True(Grammar.Advance(grammar.Program, &state, b));
        return state;
    }
}
