using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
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
        Assets.Require();
        const int threads = 4;
        var queries = BenchPrompts.Game;
        double batchedMs, legacyMs;
        using (var batched = new NeedleHost())
        {
            var channel = batched.Start(Options(threads, maxBatch: 16));
            ReceiveAll(channel, SubmitAll(channel, queries));
            var tickets = SubmitAll(channel, queries);
            var sw = Stopwatch.StartNew();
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
            sw.Stop();
            batchedMs = sw.Elapsed.TotalMilliseconds;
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
            var sw = Stopwatch.StartNew();
            ReceiveAll(channel, SubmitAll(channel, queries));
            sw.Stop();
            legacyMs = sw.Elapsed.TotalMilliseconds;
        }
        output.WriteLine($"burst-10 batched {batchedMs:0} ms vs legacy singles {legacyMs:0} ms (x{legacyMs / batchedMs:0.0})");
        Assert.True(batchedMs < legacyMs, $"batched ({batchedMs:0} ms) should beat legacy singles ({legacyMs:0} ms)");
    }

    static ChannelReply RoundTrip(NeedleChannel channel, string query)
    {
        var ticket = Submit(channel, query);
        return ReceiveAll(channel, new[] { ticket })[ticket];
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
        Assets.Require();
        const int threads = 1;
        const string query = "stop everything";
        using var batched = new NeedleHost();
        using var single = new NeedleHost();
        var batchedChannel = batched.Start(Options(threads, maxBatch: 2));
        var singleChannel = single.Start(Options(threads, maxBatch: 1));
        var batch = Assert.IsType<BatchedSession>(HostField(batched, "batch"));
        var batchedReply = RoundTrip(batchedChannel, query);
        var singleReply = RoundTrip(singleChannel, query);
        AssertSameReply(query, singleReply, batchedReply);

        long batchedTicks = long.MaxValue, singleTicks = long.MaxValue;
        for (var round = 0; round < 8; round++)
        {
            var batchedFirst = round % 2 == 0;
            var first = RoundTrip(batchedFirst ? batchedChannel : singleChannel, query);
            var second = RoundTrip(batchedFirst ? singleChannel : batchedChannel, query);
            batchedTicks = Math.Min(batchedTicks, (batchedFirst ? first : second).Reply.ElapsedTicks);
            singleTicks = Math.Min(singleTicks, (batchedFirst ? second : first).Reply.ElapsedTicks);
        }
        Assert.Equal(0, Volatile.Read(ref batch.TurnGate));
        var batchedMs = batchedTicks * 1000.0 / Reply.TicksPerSecond;
        var singleMs = singleTicks * 1000.0 / Reply.TicksPerSecond;
        output.WriteLine($"single-request inference with batching enabled {batchedMs:F2} ms vs single {singleMs:F2} ms");
        Assert.True(batchedTicks > 0 && singleTicks > 0 && batchedMs < 2 * singleMs,
            $"batched single {batchedMs:F2} ms should stay near single {singleMs:F2} ms");
    }
}
