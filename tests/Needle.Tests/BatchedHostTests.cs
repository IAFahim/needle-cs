using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Threading;
using Xunit;
using Xunit.Abstractions;
using Needle.Cli;
namespace Needle.Tests;

public sealed class BatchedHostTests
{
    readonly ITestOutputHelper output;

    public BatchedHostTests(ITestOutputHelper output) => this.output = output;

    static HostOptions Options(int threads, int maxBatch) => new()
    {
        ModelPath = Assets.Model,
        ToolsJson = BenchPrompts.GameToolsJson,
        Session = new NeedleOptions { Threads = threads, AutoDate = false, System = "", RetrievalTopK = 32 },
        StatelessQueries = true,
        MaxBatchSize = maxBatch,
    };

    static ulong Submit(NeedleChannel channel, string query)
    {
        Assert.True(channel.TrySubmitQuery(Encoding.UTF8.GetBytes(query), out var ticket), $"submit {query}");
        return ticket;
    }

    static Dictionary<ulong, ChannelReply> ReceiveAll(NeedleChannel channel, ulong[] tickets)
    {
        var pending = new HashSet<ulong>(tickets);
        var found = new Dictionary<ulong, ChannelReply>();
        var deadline = Environment.TickCount64 + 120_000;
        var spin = new SpinWait();
        while (found.Count < pending.Count)
        {
            if (Environment.TickCount64 > deadline)
                throw new TimeoutException($"only {found.Count}/{pending.Count} replies arrived");
            if (channel.TryReceive(out var reply) && pending.Contains(reply.Ticket))
                found[reply.Ticket] = reply;
            else spin.SpinOnce();
        }
        return found;
    }

    static string CallsOf(ChannelReply reply) =>
        Encoding.UTF8.GetString(Utf8.AsSpan(ref reply.Calls, reply.Reply.Utf8Length));

    static string ReasoningOf(ChannelReply reply) =>
        Encoding.UTF8.GetString(Utf8.AsSpan(ref reply.Reasoning, reply.Reply.ReasoningLength));

    static string ResponseOf(ChannelReply reply) =>
        Encoding.UTF8.GetString(Utf8.AsSpan(ref reply.Response, reply.Reply.ResponseLength));

    static void AssertSameReply(string label, ChannelReply expected, ChannelReply actual)
    {
        Assert.Equal(expected.Reply.Status, actual.Reply.Status);
        Assert.Equal(expected.Reply.Failure, actual.Reply.Failure);
        Assert.Equal(expected.Reply.Flags, actual.Reply.Flags);
        Assert.Equal(expected.Reply.CallCount, actual.Reply.CallCount);
        Assert.Equal(expected.Reply.Utf8Length, actual.Reply.Utf8Length);
        Assert.Equal(CallsOf(expected), CallsOf(actual));
        Assert.Equal(ReasoningOf(expected).Trim(), ReasoningOf(actual).Trim());
        Assert.Equal(ResponseOf(expected).Trim(), ResponseOf(actual).Trim());
        Assert.True(expected.Reply.DecodeConfidence.Equals(actual.Reply.DecodeConfidence),
            $"{label}: decode {expected.Reply.DecodeConfidence} vs {actual.Reply.DecodeConfidence}");
        Assert.True(CloseEnough(expected.Reply.HeadConfidence, actual.Reply.HeadConfidence),
            $"{label}: head {expected.Reply.HeadConfidence} vs {actual.Reply.HeadConfidence}");
        Assert.True(CloseEnough(expected.Reply.Confidence, actual.Reply.Confidence),
            $"{label}: confidence {expected.Reply.Confidence} vs {actual.Reply.Confidence}");
        Assert.Equal(expected.Reply.PromptTokens, actual.Reply.PromptTokens);
        Assert.Equal(expected.Reply.DecodeTokens, actual.Reply.DecodeTokens);
    }

    static bool CloseEnough(float expected, float actual) =>
        (float.IsNaN(expected) && float.IsNaN(actual)) || Math.Abs(expected - actual) <= 0.005;

    [Fact]
    public void BatchedHostMatchesSingleHost()
    {
        Assets.Require();
        const int threads = 4;
        var queries = new List<string>(BenchPrompts.Game) { "" }.ToArray();
        ChannelReply[] expected;
        using (var single = new NeedleHost())
        {
            var channel = single.Start(Options(threads, maxBatch: 1));
            expected = new ChannelReply[queries.Length];
            for (var i = 0; i < queries.Length; i++)
            {
                var ticket = Submit(channel, queries[i]);
                expected[i] = ReceiveAll(channel, new[] { ticket })[ticket];
            }
        }
        using (var batched = new NeedleHost())
        {
            var channel = batched.Start(Options(threads, maxBatch: 16));
            var tickets = new ulong[queries.Length];
            tickets[0] = Submit(channel, queries[0]);
            for (var i = 1; i < queries.Length; i++) tickets[i] = Submit(channel, queries[i]);
            var actual = ReceiveAll(channel, tickets);
            for (var i = 0; i < queries.Length; i++)
            {
                AssertSameReply($"query {i} ({queries[i]})", expected[i], actual[tickets[i]]);
                output.WriteLine($"[{i}] {queries[i]} -> {actual[tickets[i]].Reply.Status} " +
                    $"decode={actual[tickets[i]].Reply.DecodeTokens} conf={actual[tickets[i]].Reply.Confidence:0.###}");
            }
        }
    }

    [Fact]
    public void BatchedBurstsPublishInOrderAndBeatLegacySingles()
    {
        const int threads = 4;
        const int rounds = 5;
        var queries = Array.ConvertAll(BenchPrompts.Game, query => query == "give Lyra 3 potions" ? "move to 300, 80" : query);
        var batchedMs = new double[rounds];
        var legacyMs = new double[rounds];
        using (var batched = new NeedleHost())
        {
            var channel = batched.Start(Options(threads, maxBatch: 16));
            if (!LatencyGate.Enabled)
            {
                TimeOrderedBurst(channel, queries, false);
                return;
            }
            ReceiveAll(channel, SubmitAll(channel, queries));
            for (var round = 0; round < rounds; round++) batchedMs[round] = TimeOrderedBurst(channel, queries, LatencyGate.InjectSlowdown);
        }
        using (var legacy = new NeedleHost())
        {
            var channel = legacy.Start(new HostOptions
            {
                ModelPath = Assets.Model,
                ToolsJson = BenchPrompts.GameToolsJson,
                Session = new NeedleOptions { Threads = threads, AutoDate = false, System = "", RetrievalTopK = 32 },
                StatelessQueries = false,
                MaxBatchSize = 1,
            });
            ReceiveAll(channel, SubmitAll(channel, queries));
            for (var round = 0; round < rounds; round++)
            {
                var sw = Stopwatch.StartNew();
                ReceiveAll(channel, SubmitAll(channel, queries));
                sw.Stop();
                legacyMs[round] = sw.Elapsed.TotalMilliseconds;
            }
        }
        var batchedMedian = Median(batchedMs);
        var legacyMedian = Median(legacyMs);
        output.WriteLine($"burst-10 batched median {batchedMedian:0} ms [{string.Join(", ", Array.ConvertAll(batchedMs, ms => ms.ToString("0")))}] vs legacy singles median {legacyMedian:0} ms [{string.Join(", ", Array.ConvertAll(legacyMs, ms => ms.ToString("0")))}] (x{legacyMedian / batchedMedian:0.0})");
        Assert.True(batchedMedian < legacyMedian, $"batched median of {rounds} bursts ({batchedMedian:0} ms) should beat legacy singles ({legacyMedian:0} ms)");
    }

    static double TimeOrderedBurst(NeedleChannel channel, string[] queries, bool injectSlowdown)
    {
        var start = Stopwatch.GetTimestamp();
        var tickets = SubmitAll(channel, queries);
        var spin = new SpinWait();
        var deadline = Environment.TickCount64 + 120_000;
        for (var i = 0; i < tickets.Length; i++)
        {
            ChannelReply reply;
            while (!channel.TryReceive(out reply))
            {
                if (Environment.TickCount64 > deadline) throw new TimeoutException("burst replies stalled");
                spin.SpinOnce();
            }
            Assert.Equal(tickets[i], reply.Ticket);
            Assert.True(reply.Reply.Status is ReplyStatus.Called or ReplyStatus.Responded,
                $"burst reply {i} should serve real work, got {reply.Reply.Status}");
        }
        return LatencyGate.Elapsed(start, injectSlowdown) * 1000.0 / Stopwatch.Frequency;
    }

    static double Median(double[] samples)
    {
        var sorted = (double[])samples.Clone();
        Array.Sort(sorted);
        return sorted[sorted.Length / 2];
    }

    [PotionRequestFact]
    public void PotionRequestCallsGiveItemOrIsRefusedButNeverAnotherAction()
    {
        Assets.Require();
        const string potionRequest = "give Lyra 3 potions";
        var queries = BenchPrompts.Game;
        var potion = Array.IndexOf(queries, potionRequest);
        Assert.True(potion >= 0, $"the game burst no longer asks \"{potionRequest}\"");
        ChannelReply reply;
        using (var batched = new NeedleHost())
        {
            var channel = batched.Start(Options(threads: 4, maxBatch: 16));
            var tickets = SubmitAll(channel, queries);
            reply = ReceiveAll(channel, tickets)[tickets[potion]];
        }
        var calls = CallsOf(reply);
        var givesLyraThreePotions = reply.Reply.Status == ReplyStatus.Called && IsGiveLyraThreePotions(calls);
        var refused = reply.Reply.Status == ReplyStatus.Refused;
        var outcome = givesLyraThreePotions ? "exact give_item call" : refused ? "refused" : "wrong action";
        output.WriteLine($"{potionRequest} -> {outcome}: status {reply.Reply.Status}, head {reply.Reply.HeadConfidence:0.###}, " +
            $"confidence {reply.Reply.Confidence:0.###}, calls {calls}");
        Assert.True(givesLyraThreePotions || refused,
            $"\"{potionRequest}\" must call give_item with potion, 3 and Lyra or be refused, but the host answered {reply.Reply.Status} {calls}");
    }

    static bool IsGiveLyraThreePotions(string calls)
    {
        using var json = JsonDocument.Parse(calls);
        if (json.RootElement.ValueKind != JsonValueKind.Array || json.RootElement.GetArrayLength() != 1) return false;
        var call = json.RootElement[0];
        return call.ValueKind == JsonValueKind.Object
            && call.TryGetProperty("name", out var name) && name.ValueKind == JsonValueKind.String && name.ValueEquals("give_item")
            && call.TryGetProperty("arguments", out var arguments) && arguments.ValueKind == JsonValueKind.Object
            && arguments.TryGetProperty("item", out var item) && item.ValueKind == JsonValueKind.String && item.ValueEquals("potion")
            && arguments.TryGetProperty("count", out var count) && count.ValueKind == JsonValueKind.Number && count.TryGetInt32(out var howMany) && howMany == 3
            && arguments.TryGetProperty("to", out var to) && to.ValueKind == JsonValueKind.String && to.ValueEquals("Lyra");
    }

    static ChannelReply RoundTrip(NeedleChannel channel, ReadOnlySpan<byte> query, out long ticks, bool injectSlowdown = false)
    {
        var start = Stopwatch.GetTimestamp();
        var submitted = channel.TrySubmitQuery(query, out var ticket);
        var received = LatencyGate.Enabled ? SharedChannel.WaitForReply(channel, out var reply, 120_000) : YieldingWait(channel, out reply, 120_000);
        ticks = LatencyGate.Elapsed(start, injectSlowdown);
        Assert.True(submitted);
        Assert.True(received);
        Assert.Equal(ticket, reply.Ticket);
        return reply;
    }

    static bool YieldingWait(NeedleChannel channel, out ChannelReply reply, int timeoutMilliseconds)
    {
        var deadline = Environment.TickCount64 + timeoutMilliseconds;
        var spin = new SpinWait();
        while (Environment.TickCount64 < deadline)
        {
            if (channel.TryReceive(out reply)) return true;
            spin.SpinOnce();
        }
        reply = default;
        return false;
    }

    static ulong[] SubmitAll(NeedleChannel channel, string[] queries)
    {
        var tickets = new ulong[queries.Length];
        tickets[0] = Submit(channel, queries[0]);
        for (var i = 1; i < queries.Length; i++) tickets[i] = Submit(channel, queries[i]);
        return tickets;
    }

    static object HostField(NeedleHost host, string field) =>
        typeof(NeedleHost).GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(host)!;

    static void WaitUntilParked(NeedleHost host)
    {
        var worker = (Thread)HostField(host, "worker");
        Assert.True(SpinWait.SpinUntil(() => (worker.ThreadState & System.Threading.ThreadState.WaitSleepJoin) != 0, 10_000));
    }

    static ulong Enqueue(NeedleChannel channel, ReadOnlySpan<byte> text, ChannelRequestKind kind = ChannelRequestKind.Query)
    {
        var request = new ChannelRequest { Kind = kind, Utf8Length = text.Length };
        text.CopyTo(Utf8.AsSpan(ref request.Utf8, text.Length));
        Assert.True(channel.TryEnqueueSilent(in request, out var ticket));
        return ticket;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ToolResultContinuesTheLastQueryInTicketOrder(bool sameDrain)
    {
        using var host = new NeedleHost();
        var channel = host.Start(new HostOptions
        {
            ModelPath = Assets.Model, ToolsJson = File.ReadAllText(Assets.Tools), StatelessQueries = true, MaxBatchSize = 3,
        });
        WaitUntilParked(host);
        var first = Enqueue(channel, "what's it like in Paris right now?"u8);
        var second = Enqueue(channel, "what's it like in Lagos right now?"u8);
        var result = "{\"temp_c\":27,\"sky\":\"clear\"}"u8;
        if (!sameDrain)
        {
            channel.Wake();
            ReceiveAll(channel, [first, second]);
            WaitUntilParked(host);
        }
        var followUp = Enqueue(channel, result, ChannelRequestKind.ToolResult);
        channel.Wake();
        var actual = ReceiveAll(channel, sameDrain ? [first, second, followUp] : [followUp])[followUp];

        using var single = new NeedleHost();
        var reference = single.Start(new HostOptions
        {
            ModelPath = Assets.Model, ToolsJson = File.ReadAllText(Assets.Tools), StatelessQueries = true, MaxBatchSize = 1,
        });
        var queryTicket = Submit(reference, "what's it like in Lagos right now?");
        ReceiveAll(reference, [queryTicket]);
        Assert.True(reference.TrySubmitToolResult(result, out var resultTicket));
        var expected = ReceiveAll(reference, [resultTicket])[resultTicket];
        Assert.Equal(ReplyStatus.Responded, expected.Reply.Status);
        Assert.Equal(expected.Reply.Status, actual.Reply.Status);
        Assert.Equal(ResponseOf(expected).Trim(), ResponseOf(actual).Trim());
    }

    [Fact]
    public void BatchedDrainKeepsCompactedInputsAndRepliesInTicketOrder()
    {
        using var host = new NeedleHost();
        var channel = host.Start(new HostOptions
        {
            ModelPath = Assets.Model, ToolsJson = File.ReadAllText(Assets.Tools), StatelessQueries = true, MaxBatchSize = 3,
            Session = new NeedleOptions { Threads = 1, AutoDate = false, System = "", RetrievalTopK = 32 },
        });
        var paris = "what's it like in Paris right now?"u8;
        var lagos = "what's it like in Lagos right now?"u8;
        var expectedParis = RoundTrip(channel, paris, out _);
        var expectedLagos = RoundTrip(channel, lagos, out _);
        Assert.Equal(ReplyStatus.Called, expectedParis.Reply.Status);
        Assert.Equal(ReplyStatus.Called, expectedLagos.Reply.Status);
        Assert.NotEqual(CallsOf(expectedParis), CallsOf(expectedLagos));

        WaitUntilParked(host);
        var batch = Assert.IsType<BatchedSession>(HostField(host, "batch"));
        var turn = Volatile.Read(ref batch.TurnGate);
        var first = Enqueue(channel, paris);
        var skip = Enqueue(channel, "stop everything"u8);
        var last = Enqueue(channel, lagos);
        channel.Cancel(skip);
        channel.Wake();

        Assert.True(YieldingWait(channel, out var actual, 120_000));
        Assert.Equal(first, actual.Ticket);
        AssertSameReply("Paris", expectedParis, actual);
        Assert.True(YieldingWait(channel, out actual, 120_000));
        Assert.Equal(skip, actual.Ticket);
        Assert.Equal(ReplyStatus.Cancelled, actual.Reply.Status);
        Assert.Equal(0, actual.Reply.PromptTokens);
        Assert.Equal(0, actual.Reply.Utf8Length);
        Assert.True(YieldingWait(channel, out actual, 120_000));
        Assert.Equal(last, actual.Ticket);
        AssertSameReply("Lagos", expectedLagos, actual);
        Assert.NotEqual(turn, Volatile.Read(ref batch.TurnGate));
    }

    [Fact]
    public void BatchedFrameBudgetReportsTheLaneProgress()
    {
        using var host = new NeedleHost();
        var channel = host.Start(new HostOptions
        {
            ModelPath = Assets.Model, ToolsJson = File.ReadAllText(Assets.Tools), StatelessQueries = true, MaxBatchSize = 2,
            Session = new NeedleOptions { FrameBudget = FrameBudget.FromTokens(3) },
        });
        WaitUntilParked(host);
        var first = Enqueue(channel, "what's it like in Lagos right now?"u8);
        var second = Enqueue(channel, "what's it like in Lagos right now?"u8);
        channel.Wake();
        foreach (var reply in ReceiveAll(channel, [first, second]).Values)
        {
            Assert.Equal(ReplyStatus.Failed, reply.Reply.Status);
            Assert.Equal(FailureReason.FrameBudgetExceeded, reply.Reply.Failure);
            Assert.Equal(3, reply.Reply.DecodeTokens);
            Assert.True(reply.Reply.PromptTokens > 0);
            Assert.True(reply.Reply.FirstTokenTicks > 0);
        }
    }

    [Fact]
    public void BatchedDeclinePreservesTheEmptyCallListAndRepairFlag()
    {
        const string tools = """
[{"name":"turn_on_light","description":"Turn on a light.","triggers":["^don't turn on the kitchen light$"],"parameters":{"type":"object","properties":{"room":{"type":"string"}},"required":["room"]}}]
""";
        using var host = new NeedleHost();
        var channel = host.Start(new HostOptions
        {
            ModelPath = Assets.Model, ToolsJson = tools, StatelessQueries = true, MaxBatchSize = 2,
        });
        WaitUntilParked(host);
        var first = Enqueue(channel, "don't turn on the kitchen light"u8);
        var second = Enqueue(channel, "don't turn on the kitchen light"u8);
        channel.Wake();
        foreach (var reply in ReceiveAll(channel, [first, second]).Values)
        {
            Assert.Equal(ReplyStatus.Declined, reply.Reply.Status);
            Assert.True(reply.Reply.Flags.HasFlag(ReplyFlags.Negated));
            Assert.Equal(0, reply.Reply.CallCount);
            Assert.Equal("[]", CallsOf(reply));
        }
    }

    [Fact]
    public void RejectedTypedStartLeavesTheRunningHostAbleToBatch()
    {
        using var host = new NeedleHost();
        var options = Options(1, 2);
        var channel = host.Start(options);
        Assert.Throws<InvalidOperationException>(() => host.StartTyped<GameSink, GameCommand>(options));
        WaitUntilParked(host);
        var first = Enqueue(channel, "what's it like in Lagos right now?"u8);
        var second = Enqueue(channel, "what's it like in Lagos right now?"u8);
        channel.Wake();
        ReceiveAll(channel, [first, second]);
        Assert.NotEqual(0, Volatile.Read(ref ((BatchedSession)HostField(host, "batch")).TurnGate));
    }

    [Fact]
    public void SingleRequestLatencyMatchesSingleHost()
    {
        const int threads = 4;
        var query = "stop everything"u8;
        using var batched = new NeedleHost();
        using var single = new NeedleHost();
        var batchedChannel = batched.Start(Options(threads, maxBatch: 16));
        var singleChannel = single.Start(Options(threads, maxBatch: 1));
        var batch = Assert.IsType<BatchedSession>(HostField(batched, "batch"));
        var batchedReply = RoundTrip(batchedChannel, query, out _);
        var singleReply = RoundTrip(singleChannel, query, out _);
        AssertSameReply("stop everything", singleReply, batchedReply);
        Assert.Equal(0, Volatile.Read(ref batch.TurnGate));
        if (!LatencyGate.Enabled)
        {
            ReportInference(batchedReply.Reply.ElapsedTicks, singleReply.Reply.ElapsedTicks);
            return;
        }

        long batchedTicks = long.MaxValue, singleTicks = long.MaxValue;
        long batchedInferenceTicks = 0, singleInferenceTicks = 0;
        var injectSlowdown = LatencyGate.InjectSlowdown;
        for (var round = 0; round < 8; round++)
        {
            var batchedFirst = round % 2 == 0;
            var first = RoundTrip(batchedFirst ? batchedChannel : singleChannel, query, out var firstTicks, batchedFirst && injectSlowdown);
            var second = RoundTrip(batchedFirst ? singleChannel : batchedChannel, query, out var secondTicks, !batchedFirst && injectSlowdown);
            var batchedRound = batchedFirst ? firstTicks : secondTicks;
            var singleRound = batchedFirst ? secondTicks : firstTicks;
            if (batchedRound < batchedTicks)
            {
                batchedTicks = batchedRound;
                batchedInferenceTicks = (batchedFirst ? first : second).Reply.ElapsedTicks;
            }
            if (singleRound < singleTicks)
            {
                singleTicks = singleRound;
                singleInferenceTicks = (batchedFirst ? second : first).Reply.ElapsedTicks;
            }
        }
        Assert.Equal(0, Volatile.Read(ref batch.TurnGate));
        var batchedMs = batchedTicks * 1000.0 / Stopwatch.Frequency;
        var singleMs = singleTicks * 1000.0 / Stopwatch.Frequency;
        var ratio = (double)batchedTicks / singleTicks;
        output.WriteLine($"single-request round trip: batched {batchedMs:F2} ms, single {singleMs:F2} ms ({ratio:F2}x)");
        ReportInference(batchedInferenceTicks, singleInferenceTicks);
        Assert.True(ratio < 1.5, $"batched round trip must stay below 1.50x single: {batchedMs:F2} ms vs {singleMs:F2} ms ({ratio:F2}x)");
    }

    void ReportInference(long batchedTicks, long singleTicks) =>
        output.WriteLine($"reply-reported inference: batched {batchedTicks * 1000.0 / Reply.TicksPerSecond:F2} ms, " +
            $"single {singleTicks * 1000.0 / Reply.TicksPerSecond:F2} ms");
}
