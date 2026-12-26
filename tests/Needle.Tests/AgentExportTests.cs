using System.Text;
using System.Text.Json;
using Xunit;

namespace Needle.Tests;

public sealed class AgentExportTests
{
    [Fact]
    public unsafe void ExportedAgentConstrainsCallsWithoutLoadingWeights()
    {
        using var input = typeof(AgentExportTests).Assembly.GetManifestResourceStream("agent.json")!;
        using var document = JsonDocument.Parse(input);
        var agent = document.RootElement;
        Assert.Equal(1, agent.GetProperty("version").GetInt32());
        Assert.Equal("needle3.cact", agent.GetProperty("model").GetString());
        Assert.Equal(5000000000L, agent.GetProperty("expectedBytes").GetInt64());
        Assert.False(agent.GetProperty("prefault").GetBoolean());
        Assert.False(agent.GetProperty("warmUp").GetBoolean());
        Assert.Equal("Repeat?", agent.GetProperty("unsureLine").GetString());

        var floor = agent.GetProperty("refuseBelow").GetSingle();
        var options = new AgentOptions
        {
            Threading = ThreadPolicy.Game.WithThreads(agent.GetProperty("threads").GetInt32()),
            RefuseBelow = floor == 0 ? -1f : floor,
            Stateless = !agent.GetProperty("remember").GetBoolean(),
            ReasoningBudget = agent.GetProperty("think").GetBoolean() ? 0 : AgentOptions.NoReasoning,
            AutoDate = agent.GetProperty("knowsTheDate").GetBoolean() ? Toggle.On : Toggle.Off,
            RetrievalTopK = agent.GetProperty("onlyBestTools").GetInt32()
        }.ToNeedleOptions(agent.GetProperty("persona").GetString());

        Assert.Equal("Guard \"A\".\nStay here.", options.System);
        Assert.Equal(3, options.Threading!.Value.Threads);
        Assert.Equal(0f, options.RefuseBelow);
        Assert.False(options.Stateless);
        Assert.Equal(0, options.ReasoningBudget);
        Assert.True(options.AutoDate);
        Assert.Equal(1, options.RetrievalTopK);

        var set = new ToolSet(agent.GetProperty("tools").GetRawText());
        Assert.Equal("SetLight", set.OriginalName("set_light"));
        Assert.Equal("RoomName", set.OriginalProperty("set_light", "room_name"));
        using var grammar = new Grammar(set.Tools);
        bool Accepts(string call)
        {
            var state = Grammar.Start(grammar.Program);
            foreach (var value in Encoding.UTF8.GetBytes(call))
                if (!Grammar.Advance(grammar.Program, &state, value)) return false;
            return Grammar.Complete(state);
        }

        Assert.True(Accepts("""[{"name":"set_light","arguments":{"room_name":"den"}}]"""));
        Assert.True(Accepts("""[{"name":"set_light","arguments":{"room_name":"hall"}}]"""));
        Assert.False(Accepts("""[{"name":"set_light","arguments":{"room_name":"attic"}}]"""));
        Assert.False(Accepts("""[{"name":"set_light","arguments":{}}]"""));
        Assert.False(Accepts("""[{"name":"unlock","arguments":{"room_name":"den"}}]"""));
    }
}
