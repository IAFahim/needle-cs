using Xunit;

namespace Needle.Tests;

public sealed unsafe class TokenTrieWorkspaceTests
{
    [Fact]
    public void SharedTrieAndInterleavedClonesMatchStandaloneMasks()
    {
        const string tools = """
        [{"name":"setLight","parameters":{"type":"object","properties":{"roomName":{"type":"string","maxLength":6},
          "mode":{"type":"string","enum":["on","off","dim"]},
          "opts":{"type":"object","properties":{"fade":{"type":"boolean"},"ratio":{"type":"number"}},"required":["fade"]}},
          "required":["roomName","mode"]}},
         {"name":"ping","parameters":{"type":"object","properties":{}}}]
        """;
        using var model = Model.Open(Assets.Model);
        using var grammar = new Grammar(new ToolSet(tools).Tools);
        using var tokenizer = new Tokenizer(model);
        using var standalone = new TokenTrie(tokenizer, model.VocabSize);
        var source = model.GetVocabulary().Trie;
        using var left = new TokenTrie(source);
        using var right = new TokenTrie(source);
        var first = """[{"name":"set_light","arguments":{"room_name":"hall","mode":"dim","opts":{"fade":true,"ratio":2.5}}}]"""u8;
        var second = """[{"name":"ping","arguments":{}}]"""u8;
        var a = Grammar.Start(grammar.Program);
        var b = Grammar.Start(grammar.Program, route: 2);
        var expected = new uint[source.Words];
        var actual = new uint[source.Words];
        fixed (uint* e = expected, m = actual)
        {
            for (var i = 0; i <= first.Length; i++)
            {
                standalone.Allow(grammar.Program, b, e);
                right.Allow(grammar.Program, b, m);
                Assert.Equal(expected, actual);
                standalone.Allow(grammar.Program, a, e);
                left.Allow(grammar.Program, a, m);
                Assert.Equal(expected, actual);
                source.Allow(grammar.Program, a, m);
                Assert.Equal(expected, actual);
                if (i < first.Length) Assert.True(Grammar.Advance(grammar.Program, &a, first[i]));
                if (i < second.Length) Assert.True(Grammar.Advance(grammar.Program, &b, second[i]));
            }
            Assert.All(actual, word => Assert.Equal(0u, word));
        }
        Assert.True(Grammar.Complete(a));
        Assert.True(Grammar.Complete(b));
    }
}
