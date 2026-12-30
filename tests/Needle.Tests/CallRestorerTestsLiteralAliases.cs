using System;
using System.Text;
using System.Text.Json;
using Xunit;

namespace Needle.Tests;

public sealed unsafe class CallRestorerTestsLiteralAliases
{
    const string Literal = """{"display_name":"literal"}""";

    static ToolSet Build(string keyword) => new(
        "{\"name\":\"PickName\",\"parameters\":{\"type\":\"object\",\"properties\":{\"DisplayName\":{\"type\":\"string\"},\"Payload\":{\"" +
        keyword + "\":" + (keyword == "enum" ? "[" + Literal + ",\"OtherOption\"]" : Literal) +
        "}},\"required\":[\"DisplayName\",\"Payload\"]}}");

    static bool Accepts(ToolSet set, string generated)
    {
        using var grammar = new Grammar(set.Tools);
        var state = Grammar.Start(grammar.Program);
        foreach (var b in Encoding.UTF8.GetBytes(generated))
            if (!Grammar.Advance(grammar.Program, &state, b)) return false;
        return Grammar.Complete(state);
    }

    static string Call(string payload) =>
        """[{"name":"pick_name","arguments":{"display_name":"Alice","payload":""" + payload + "}}]";

    [Theory]
    [InlineData("const")]
    [InlineData("enum")]
    public void RestoresDeclaredAliasWithoutRewritingLiteralDataKey(string keyword)
    {
        var set = Build(keyword);
        Assert.Equal("PickName", set.OriginalName("pick_name"));
        Assert.Equal("DisplayName", set.OriginalProperty("pick_name", "display_name"));
        Assert.Equal("Payload", set.OriginalProperty("pick_name", "payload"));

        using var rendered = JsonDocument.Parse(set.Render());
        var schema = rendered.RootElement[0].GetProperty("parameters").GetProperty("properties").GetProperty("payload");
        var literal = schema.GetProperty(keyword);
        Assert.Equal(Literal, (keyword == "enum" ? literal[0] : literal).GetRawText());

        var generated = Call(Literal);
        Assert.True(Accepts(set, generated));
        Assert.False(Accepts(set, Call("""{"DisplayName":"literal"}""")));

        var destination = new byte[512];
        var scratch = new byte[64];
        var spans = new CallSpan[1];
        Assert.True(CallRestorer.TryRestore(set.Aliases, Encoding.UTF8.GetBytes(generated), destination, scratch, spans, out var required, out var count));
        Assert.Equal(1, count);
        using var parsed = JsonDocument.Parse(destination.AsMemory(0, required));
        var call = parsed.RootElement[0];
        Assert.Equal("PickName", call.GetProperty("name").GetString());
        var arguments = call.GetProperty("arguments");
        Assert.Equal("Alice", arguments.GetProperty("DisplayName").GetString());
        Assert.False(arguments.TryGetProperty("display_name", out _));
        var payload = arguments.GetProperty("Payload");
        Assert.Equal(Literal, payload.GetRawText());
        Assert.False(payload.TryGetProperty("DisplayName", out _));
    }

    [Fact]
    public void NestedAndArrayLiteralsDoNotChangeUnconstrainedAliases()
    {
        var set = new ToolSet("""
            {"name":"PickName","parameters":{"type":"object","properties":{
              "DisplayName":{"type":"string"},
              "Nested":{"type":"object","properties":{"Payload":{"const":{"display_name":"literal","items":[{"display_name":"inner"}]}}},"required":["Payload"]},
              "Values":{"type":"array","items":{"enum":[{"display_name":"literal"},"OtherOption"]}},
              "MetaData":{"type":"object"},
              "Choice":{"anyOf":[{"const":{"display_name":"literal"}},{"enum":[{"display_name":"other"},"Alternative"]}]}
            },"required":["DisplayName","Nested","Values","MetaData","Choice"]}}
            """);
        const string generated = """[{"name":"pick_name","arguments":{"display_name":"Alice","nested":{"payload":{"display_name":"literal","items":[{"display_name":"inner"}]}},"values":[{"display_name":"literal"},"OtherOption",{"display_name":"literal"}],"meta_data":{"payload":{"display_name":"legacy"}},"choice":{"display_name":"other"}}}]""";
        Assert.True(Accepts(set, generated));

        var destination = new byte[1024];
        var spans = new CallSpan[1];
        var bytes = Encoding.UTF8.GetBytes(generated);
        Assert.True(CallRestorer.TryRestore(set.Aliases, bytes, destination, new byte[64], spans, out var required, out var count));
        Assert.Equal(1, count);
        using var parsed = JsonDocument.Parse(destination.AsMemory(0, required));
        var arguments = parsed.RootElement[0].GetProperty("arguments");
        Assert.Equal("Alice", arguments.GetProperty("DisplayName").GetString());
        var nested = arguments.GetProperty("Nested").GetProperty("Payload");
        Assert.Equal("""{"display_name":"literal","items":[{"display_name":"inner"}]}""", nested.GetRawText());
        var values = arguments.GetProperty("Values");
        Assert.Equal(Literal, values[0].GetRawText());
        Assert.Equal("OtherOption", values[1].GetString());
        Assert.Equal(Literal, values[2].GetRawText());
        Assert.Equal("legacy", arguments.GetProperty("MetaData").GetProperty("Payload").GetProperty("DisplayName").GetString());
        Assert.Equal("""{"display_name":"other"}""", arguments.GetProperty("Choice").GetRawText());

        var smallSpans = new CallSpan[1];
        Assert.True(CallRestorer.TryRestore(set.Aliases, bytes, new byte[5], new byte[64], smallSpans, out var needed, out var smallCount));
        Assert.Equal(required, needed);
        Assert.Equal(count, smallCount);
        Assert.Equal(spans[0].ArgumentsStart, smallSpans[0].ArgumentsStart);
        Assert.Equal(spans[0].ArgumentsLength, smallSpans[0].ArgumentsLength);
    }

    [Fact]
    public void EscapedDeclaredKeyStillSelectsTheOpaqueLiteralPath()
    {
        var set = Build("const");
        const string generated = """[{"name":"pick_name","arguments":{"d\u0069splay_name":"Alice","p\u0061yload":{"d\u0069splay_name":"literal"}}}]""";
        var destination = new byte[512];
        Assert.True(CallRestorer.TryRestore(set.Aliases, Encoding.UTF8.GetBytes(generated), destination, new byte[64], new CallSpan[1], out var required, out var count));
        Assert.Equal(1, count);
        using var parsed = JsonDocument.Parse(destination.AsMemory(0, required));
        var arguments = parsed.RootElement[0].GetProperty("arguments");
        Assert.Equal("Alice", arguments.GetProperty("DisplayName").GetString());
        Assert.Equal(Literal, arguments.GetProperty("Payload").GetRawText());
    }

    [Theory]
    [InlineData("anyOf", false)]
    [InlineData("anyOf", true)]
    [InlineData("oneOf", false)]
    [InlineData("oneOf", true)]
    public void MixedEnclosingUnionOrdinaryBranchKeepsDeclaredAliases(string union, bool discriminatorLast)
    {
        const string schema = """
            {"name":"PickName","parameters":{"type":"object","properties":{
              "DisplayName":{"type":"string"},
              "Payload":{"anyOf":[
                {"type":"object","properties":{"Kind":{"const":"opaque"},"Data":{"const":{"display_name":"literal"}}},"required":["Kind","Data"]},
                {"type":"object","properties":{"Kind":{"const":"mapped"},"Data":{"type":"object","properties":{"DisplayName":{"type":"string"}},"required":["DisplayName"]}},"required":["Kind","Data"]}
              ]}
            },"required":["DisplayName","Payload"]}}
            """;
        var set = new ToolSet(schema.Replace("\"anyOf\"", "\"" + union + "\""));
        var payload = discriminatorLast ? """{"data":{"display_name":"literal"},"kind":"mapped"}""" : """{"kind":"mapped","data":{"display_name":"literal"}}""";
        var generated = Call(payload);
        Assert.True(Accepts(set, generated));
        Assert.False(Accepts(set, generated.Replace("\"mapped\"", "\"neither\"")));

        var destination = new byte[512];
        var spans = new CallSpan[1];
        Assert.True(CallRestorer.TryRestore(set.Aliases, Encoding.UTF8.GetBytes(generated), destination, new byte[64], spans, out var required, out var count));
        Assert.Equal(1, count);
        using var parsed = JsonDocument.Parse(destination.AsMemory(0, required));
        var arguments = parsed.RootElement[0].GetProperty("arguments");
        Assert.Equal("Alice", arguments.GetProperty("DisplayName").GetString());
        var restored = arguments.GetProperty("Payload");
        Assert.Equal("mapped", restored.GetProperty("Kind").GetString());
        Assert.Equal("literal", restored.GetProperty("Data").GetProperty("DisplayName").GetString());
        Assert.False(restored.GetProperty("Data").TryGetProperty("display_name", out _));
    }
}
