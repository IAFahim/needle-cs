using System;
using System.IO;
using System.Text;
using Xunit;

namespace Needle.Tests;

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
