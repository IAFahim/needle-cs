using System.Text;
using System.Text.Json;
using Xunit;

namespace Needle.Tests;

public sealed unsafe class SchemaLimitsGrammarTestsLiteralValues
{
    static ToolSet Build(string valueSchema) => new(
        "{\"name\":\"pick\",\"parameters\":{\"type\":\"object\",\"properties\":{\"p0\":" +
        valueSchema + "},\"required\":[\"p0\"]}}");

    static ToolSet Literal(string keyword, string value) =>
        Build("{\"" + keyword + "\":" + (keyword == "enum" ? "[" + value + ",\"OtherOption\"]" : value) + "}");

    static bool Accepts(ToolSet set, string value)
    {
        using var grammar = new Grammar(set.Tools);
        var state = Grammar.Start(grammar.Program);
        foreach (var b in Encoding.UTF8.GetBytes("[{\"name\":\"pick\",\"arguments\":{\"p0\":" + value + "}}]"))
            if (!Grammar.Advance(grammar.Program, &state, b)) return false;
        return Grammar.Complete(state);
    }

    [Theory]
    [InlineData("const", "{\"required\":[\"RoomName\"]}")]
    [InlineData("enum", "{\"required\":[\"RoomName\"]}")]
    [InlineData("const", "[{\"properties\":{\"DisplayName\":\"ok\"},\"required\":[\"DisplayName\"]}]")]
    [InlineData("enum", "[{\"properties\":{\"DisplayName\":\"ok\"},\"required\":[\"DisplayName\"]}]")]
    [InlineData("const", "\"RoomName\"")]
    [InlineData("enum", "\"RoomName\"")]
    public void SchemaLiteralDataSurvivesToolSetRendering(string keyword, string literal)
    {
        using var input = JsonDocument.Parse(literal);
        using var rendered = JsonDocument.Parse(Literal(keyword, literal).Render());
        var actual = rendered.RootElement[0].GetProperty("parameters").GetProperty("properties").GetProperty("p0").GetProperty(keyword);
        Assert.Equal(input.RootElement.GetRawText(), (keyword == "enum" ? actual[0] : actual).GetRawText());
    }

    [Theory]
    [InlineData("const", "{\"required\":[\"RoomName\"]}", "{\"required\":[\"RoomName\"]}", true)]
    [InlineData("const", "{\"required\":[\"RoomName\"]}", "{\"required\":[\"room_name\"]}", false)]
    [InlineData("enum", "{\"required\":[\"RoomName\"]}", "{\"required\":[\"RoomName\"]}", true)]
    [InlineData("enum", "{\"required\":[\"RoomName\"]}", "{\"required\":[\"room_name\"]}", false)]
    [InlineData("const", "[{\"properties\":{\"DisplayName\":\"ok\"},\"required\":[\"DisplayName\"]}]", "[{\"properties\":{\"DisplayName\":\"ok\"},\"required\":[\"DisplayName\"]}]", true)]
    [InlineData("const", "[{\"properties\":{\"DisplayName\":\"ok\"},\"required\":[\"DisplayName\"]}]", "[{\"properties\":{\"display_name\":\"ok\"},\"required\":[\"display_name\"]}]", false)]
    [InlineData("enum", "[{\"properties\":{\"DisplayName\":\"ok\"},\"required\":[\"DisplayName\"]}]", "[{\"properties\":{\"DisplayName\":\"ok\"},\"required\":[\"DisplayName\"]}]", true)]
    [InlineData("enum", "[{\"properties\":{\"DisplayName\":\"ok\"},\"required\":[\"DisplayName\"]}]", "[{\"properties\":{\"display_name\":\"ok\"},\"required\":[\"display_name\"]}]", false)]
    [InlineData("const", "\"RoomName\"", "\"RoomName\"", true)]
    [InlineData("const", "\"RoomName\"", "\"room_name\"", false)]
    [InlineData("enum", "{\"required\":[\"RoomName\"]}", "\"OtherOption\"", true)]
    [InlineData("enum", "{\"required\":[\"RoomName\"]}", "\"other_option\"", false)]
    public void GrammarUsesTheOriginalJsonLiteral(string keyword, string literal, string value, bool expected)
    {
        using var parsed = JsonDocument.Parse(value);
        Assert.Equal(expected, Accepts(Literal(keyword, literal), value));
    }

    [Fact]
    public void ActualNestedSchemaStillRenamesPropertiesAndRequiredNames()
    {
        var set = Build("{\"type\":\"object\",\"properties\":{\"DisplayName\":{\"type\":\"string\"}},\"required\":[\"DisplayName\"]}");
        using var rendered = JsonDocument.Parse(set.Render());
        var schema = rendered.RootElement[0].GetProperty("parameters").GetProperty("properties").GetProperty("p0");
        Assert.True(schema.GetProperty("properties").TryGetProperty("display_name", out _));
        Assert.Equal("display_name", schema.GetProperty("required")[0].GetString());
        Assert.Equal("DisplayName", set.OriginalProperty("pick", "display_name"));
        Assert.True(Accepts(set, "{\"display_name\":\"ok\"}"));
        Assert.False(Accepts(set, "{}"));
        Assert.False(Accepts(set, "{\"DisplayName\":\"ok\"}"));
    }
}
