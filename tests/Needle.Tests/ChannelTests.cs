using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading;
using Xunit;

namespace Needle.Tests;

public sealed class ChannelTests : IDisposable
{
    const int Capacity = 4;

    readonly NeedleChannel channel;

    public ChannelTests() => channel = NeedleChannel.Allocate(Capacity, Capacity);

    public void Dispose() => channel.Free();

    readonly struct DisposableChannel : IDisposable
    {
        public readonly NeedleChannel Channel;
        public DisposableChannel(NeedleChannel channel) => Channel = channel;
        public void Dispose() => Channel.Free();
    }

    [Fact]
    public void SubmitThenClaimAndReplyRoundTripsThroughTheRing()
    {
        Assert.True(channel.TrySubmitQuery("what's it like in Lagos right now?"u8, out var ticket));
        Assert.True(channel.TrySubmitToolResult("{\"city\":\"Lagos\"}"u8, out var toolTicket));
        Assert.True(channel.HasPendingRequest);
        Assert.False(channel.HasCompletedReply);

        Assert.True(channel.TryClaim(out var request, out var claimedTicket));
        Assert.Equal(ticket, claimedTicket);
        Assert.Equal(ChannelRequestKind.Query, request.Kind);
        Assert.True("what's it like in Lagos right now?"u8.SequenceEqual(Utf8.AsSpan(ref request.Utf8, request.Utf8Length)));

        Assert.True(channel.TryClaim(out request, out claimedTicket));
        Assert.Equal(toolTicket, claimedTicket);
        Assert.Equal(ChannelRequestKind.ToolResult, request.Kind);

        ChannelReply reply = default;
        reply.Ticket = ticket;
        reply.Reply = reply.Reply with { Utf8Length = 7 };
        "{\"x\":1}"u8.CopyTo(Utf8.AsSpan(ref reply.Calls, reply.Reply.Utf8Length));
        Assert.True(channel.TryPublishReply(in reply));

        Assert.True(channel.TryReceive(out var received));
        Assert.Equal(ticket, received.Ticket);
        Assert.True("{\"x\":1}"u8.SequenceEqual(Utf8.AsSpan(ref received.Calls, received.Reply.Utf8Length)));
        Assert.False(channel.HasPendingRequest);
        Assert.False(channel.HasCompletedReply);
        Assert.False(channel.TryReceive(out _));
    }

    [Fact]
    public void RingIsBoundedAndRejectsWhenFull()
    {
        Span<byte> payload = stackalloc byte[1];
        for (var i = 0; i < Capacity; i++)
        {
            payload[0] = (byte)"abcdefgh"[i];
            Assert.True(channel.TrySubmitQuery(payload, out _));
        }
        Assert.False(channel.TrySubmitQuery("overflow"u8, out _));

        for (var i = 0; i < Capacity; i++) Assert.True(channel.TryClaim(out _, out _));
        Assert.False(channel.TryClaim(out _, out _));

        Assert.True(channel.TrySubmitQuery("fits again"u8, out _));
    }

    [Fact]
    public void ARingAskedForOneCellKeepsTwoQueuedRequestsAndReplies()
    {
        using var single = new DisposableChannel(NeedleChannel.Allocate(1, 1));
        var channel = single.Channel;
        for (ulong round = 0; round < 50; round++)
        {
            Assert.True(channel.TrySubmitQuery("first"u8, out var first));
            Assert.True(channel.TrySubmitQuery("second"u8, out var second));
            Assert.False(channel.TrySubmitQuery("overflow"u8, out _));
            Assert.True(channel.TryClaim(out var request, out var claimed));
            Assert.Equal(first, claimed);
            Assert.True("first"u8.SequenceEqual(Utf8.AsSpan(ref request.Utf8, request.Utf8Length)));
            Assert.True(channel.TryClaim(out request, out claimed));
            Assert.Equal(second, claimed);
            Assert.True("second"u8.SequenceEqual(Utf8.AsSpan(ref request.Utf8, request.Utf8Length)));
            Assert.False(channel.TryClaim(out _, out _));

            Assert.True(channel.TryPublishReply(new ChannelReply { Ticket = first }));
            Assert.True(channel.TryPublishReply(new ChannelReply { Ticket = second }));
            Assert.False(channel.TryPublishReply(new ChannelReply { Ticket = ulong.MaxValue }));
            Assert.True(channel.TryReceive(out var received));
            Assert.Equal(first, received.Ticket);
            Assert.True(channel.TryReceive(out received));
            Assert.Equal(second, received.Ticket);
            Assert.False(channel.TryReceive(out _));
        }
    }

    [Fact]
    public void RingPositionsWrapWithoutCorruption()
    {
        var roundTrips = 10_000;
        Span<byte> payload = stackalloc byte[8];
        for (var i = 0; i < roundTrips; i++)
        {
            BinaryPrimitives.WriteInt64LittleEndian(payload, i);
            Assert.True(channel.TrySubmitQuery(payload, out var ticket));
            Assert.True(channel.TryClaim(out var request, out _));
            Assert.Equal(i, BinaryPrimitives.ReadInt64LittleEndian(Utf8.AsSpan(ref request.Utf8, request.Utf8Length)));

            ChannelReply reply = default;
            reply.Ticket = ticket;
            Assert.True(channel.TryPublishReply(in reply));
            Assert.True(channel.TryReceive(out var received));
            Assert.Equal((ulong)i, received.Ticket);
        }
    }

    [Fact]
    public void TicketsAreMonotonicAndConsumedInSubmissionOrder()
    {
        using var big = new DisposableChannel(NeedleChannel.Allocate(1024, 1024));
        var channel = big.Channel;
        Span<byte> payload = stackalloc byte[1];
        for (var i = 0; i < 1_000; i++)
        {
            payload[0] = (byte)i;
            Assert.True(channel.TrySubmitQuery(payload, out var ticket));
        }
        for (var i = 0; i < 1_000; i++)
        {
            Assert.True(channel.TryClaim(out _, out var ticket));
            Assert.Equal((ulong)i, ticket);
        }
    }

    const int WorkerJoinTimeoutMilliseconds = 60_000;

    sealed class WorkerStop
    {
        int requested;

        public bool IsRequested => Volatile.Read(ref requested) != 0;
        public void Request() => Volatile.Write(ref requested, 1);
    }

    static bool StopJoinAndRelease(WorkerStop stop, Thread[] workers, int started, Action release, int milliseconds)
    {
        stop.Request();
        var deadline = Environment.TickCount64 + milliseconds;
        for (var i = 0; i < started; i++)
            if (!workers[i].Join((int)Math.Max(0, deadline - Environment.TickCount64))) return false;
        release();
        return true;
    }

    [Fact]
    public void WorkerCleanupReleasesOnlyAfterStartedWorkersExit()
    {
        var stop = new WorkerStop();
        var ready = 0;
        var mayExit = 0;
        var exited = 0;
        var releases = 0;
        var worker = new Thread(() =>
        {
            Volatile.Write(ref ready, 1);
            if (SpinWait.SpinUntil(() => stop.IsRequested && Volatile.Read(ref mayExit) != 0, WorkerJoinTimeoutMilliseconds))
                Volatile.Write(ref exited, 1);
        }) { IsBackground = true };
        var completed = new Thread(static () => { }) { IsBackground = true };
        Thread[] workers = [completed, worker, new Thread(static () => { })];
        void Release()
        {
            Assert.Equal(1, Volatile.Read(ref exited));
            releases++;
        }

        completed.Start();
        Assert.True(completed.Join(WorkerJoinTimeoutMilliseconds));
        worker.Start();
        try
        {
            Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref ready) != 0, WorkerJoinTimeoutMilliseconds));
            Assert.False(StopJoinAndRelease(stop, workers, 2, Release, 0));
            Assert.True(stop.IsRequested);
            Assert.Equal(0, releases);
            Volatile.Write(ref mayExit, 1);
            Assert.True(StopJoinAndRelease(stop, workers, 2, Release, WorkerJoinTimeoutMilliseconds));
            Assert.Equal(1, releases);
        }
        finally
        {
            stop.Request();
            Volatile.Write(ref mayExit, 1);
            Assert.True(worker.Join(WorkerJoinTimeoutMilliseconds));
        }
    }

    static void RequireWorkerExit(Thread worker, int milliseconds, ref int remaining, string role, int index, int capacity, int total)
    {
        var before = Volatile.Read(ref remaining);
        if (worker.Join(milliseconds)) return;
        Assert.Fail(WorkerTimeout(role, index, capacity, total, milliseconds, before, Volatile.Read(ref remaining)));
    }

    static string WorkerTimeout(string role, int index, int capacity, int total, int milliseconds, int before, int after) =>
        $"{role} did not finish: worker={index}, capacity={capacity}, waitMs={milliseconds}, " +
        $"total={total}, remaining={before}->{after}, completedDuringJoin={before - after}";

    public sealed class WorkerProgressTests
    {
        [Theory]
        [InlineData(22, 22, 0)]
        [InlineData(22, 20, 2)]
        public void WorkerTimeoutReportsObservedProgress(int before, int after, int completed)
        {
            var message = WorkerTimeout("producer", 1, 1, 32, WorkerJoinTimeoutMilliseconds, before, after);
            Assert.Equal($"producer did not finish: worker=1, capacity=1, waitMs=60000, total=32, remaining={before}->{after}, completedDuringJoin={completed}", message);
        }

        [Fact]
        public void BlockedManagedWorkerReportsOutstandingTicketsWithoutReleasingIt()
        {
            using var release = new ManualResetEventSlim();
            var worker = new Thread(() => release.Wait()) { IsBackground = true };
            var remaining = 22;
            worker.Start();
            try
            {
                var failure = Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => RequireWorkerExit(worker, 0, ref remaining, "consumer", 2, 1, 32));
                Assert.Contains("consumer did not finish: worker=2, capacity=1, waitMs=0, total=32, remaining=22->22, completedDuringJoin=0", failure.Message);
                Assert.True(worker.IsAlive);
            }
            finally
            {
                release.Set();
                Assert.True(worker.Join(WorkerJoinTimeoutMilliseconds));
            }
        }
    }

    [Theory]
    [InlineData(256, 262_144)]
    [InlineData(1, 8_192)]
    public void MultipleProducersAndConsumersLoseNoTickets(int capacity, int perProducer)
    {
        const int producers = 4, consumers = 4;
        var stop = new WorkerStop();
        var workers = new Thread[consumers + producers];
        var started = 0;
        Exception? error = null;
        var stress = NeedleChannel.Allocate(capacity, capacity);
        try
        {
            var remaining = producers * perProducer;
            var seen = new int[producers * perProducer];
            string? failure = null;

            for (var p = 0; p < producers; p++)
            {
                var producer = p;
                workers[consumers + p] = new Thread(() =>
                {
                    try
                    {
                        var spin = new SpinWait();
                        Span<byte> payload = stackalloc byte[12];
                        for (long seq = 1; seq <= perProducer; seq++)
                        {
                            BinaryPrimitives.WriteInt32LittleEndian(payload, producer);
                            BinaryPrimitives.WriteInt64LittleEndian(payload.Slice(4), seq);
                            for (;;)
                            {
                                if (stop.IsRequested) return;
                                if (stress.TrySubmitQuery(payload, out _))
                                {
                                    spin.Reset();
                                    break;
                                }
                                spin.SpinOnce();
                            }
                        }
                    }
                    catch (Exception e)
                    {
                        Interlocked.CompareExchange(ref failure, e.ToString(), null);
                        stop.Request();
                    }
                }) { IsBackground = true };
            }

            for (var c = 0; c < consumers; c++)
            {
                workers[c] = new Thread(() =>
                {
                    try
                    {
                        var spin = new SpinWait();
                        while (!stop.IsRequested)
                        {
                            if (stress.TryClaim(out var request, out _))
                            {
                                spin.Reset();
                                var payload = Utf8.AsSpan(ref request.Utf8, request.Utf8Length);
                                var producer = BinaryPrimitives.ReadInt32LittleEndian(payload);
                                var seq = BinaryPrimitives.ReadInt64LittleEndian(payload.Slice(4));
                                var index = producer * perProducer + (int)(seq - 1);
                                if (Interlocked.Exchange(ref seen[index], 1) != 0)
                                {
                                    Interlocked.CompareExchange(ref failure, $"producer {producer} seq {seq} delivered twice", null);
                                    stop.Request();
                                    return;
                                }
                                if (Interlocked.Decrement(ref remaining) == 0) return;
                            }
                            else if (Volatile.Read(ref remaining) == 0) return;
                            else spin.SpinOnce();
                        }
                    }
                    catch (Exception e)
                    {
                        Interlocked.CompareExchange(ref failure, e.ToString(), null);
                        stop.Request();
                    }
                }) { IsBackground = true };
            }

            foreach (var worker in workers)
            {
                worker.Start();
                started++;
            }
            for (var i = consumers; i < workers.Length; i++)
                RequireWorkerExit(workers[i], WorkerJoinTimeoutMilliseconds, ref remaining, "producer", i - consumers, capacity, seen.Length);
            for (var i = 0; i < consumers; i++)
                RequireWorkerExit(workers[i], WorkerJoinTimeoutMilliseconds, ref remaining, "consumer", i, capacity, seen.Length);

            Assert.Null(failure);
            Assert.Equal(0, Volatile.Read(ref remaining));
        }
        catch (Exception e)
        {
            error = e;
            throw;
        }
        finally
        {
            if (!StopJoinAndRelease(stop, workers, started, stress.Free, WorkerJoinTimeoutMilliseconds))
            {
                var cleanup = new TimeoutException("channel workers did not stop; channel storage was not freed");
                throw error == null ? cleanup : new AggregateException(error, cleanup);
            }
        }
    }

    [Fact]
    public void CancellationFlagsAreVisiblePerTicket()
    {
        Assert.True(channel.TrySubmitQuery("one"u8, out var first));
        Assert.True(channel.TrySubmitQuery("two"u8, out var second));
        Assert.True(channel.TrySubmitQuery("three"u8, out var third));

        channel.Cancel(second);
        channel.Cancel(second);

        Assert.False(channel.IsCancelled(first));
        Assert.True(channel.IsCancelled(second));
        Assert.False(channel.IsCancelled(third));
    }

    [Fact]
    public void OldTicketDoesNotCancelNewTicket()
    {
        using var storage = new DisposableChannel(NeedleChannel.Allocate());
        var channel = storage.Channel;
        for (ulong ticket = 0; ticket < 64; ticket++)
        {
            Assert.True(channel.TrySubmitQuery("answered"u8, out _));
            Assert.True(channel.TryClaim(out _, out var claimed));
            Assert.Equal(ticket, claimed);
            Assert.True(channel.TryPublishReply(new ChannelReply { Ticket = claimed }));
        }

        Assert.True(channel.TrySubmitQuery("claimed"u8, out _));
        Assert.True(channel.TryClaim(out _, out _));
        ulong last = 0;
        for (var i = 0; i < 64; i++)
            Assert.True(channel.TrySubmitQuery("queued"u8, out last));

        Assert.Equal(128UL, last);
        channel.Cancel(0);
        Assert.True(channel.IsCancelled(0));
        Assert.False(channel.IsCancelled(last));
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(64, 64)]
    [InlineData(3, 65)]
    public void CancellationCoversEveryOutstandingTicket(int requestCapacity, int replyCapacity)
    {
        using var storage = new DisposableChannel(NeedleChannel.Allocate(requestCapacity, replyCapacity));
        var channel = storage.Channel;
        NeedleChannel.ComputeLayout(requestCapacity, replyCapacity, out var requests, out var replies, out _, out _);
        for (var i = 0; i < replies; i++)
        {
            Assert.True(channel.TrySubmitQuery("answered"u8, out _));
            Assert.True(channel.TryClaim(out _, out var ticket));
            Assert.True(channel.TryPublishReply(new ChannelReply { Ticket = ticket }));
        }
        for (var i = 0; i < NeedleHost.MaxBatchCeiling; i++)
        {
            Assert.True(channel.TrySubmitQuery("claimed"u8, out _));
            Assert.True(channel.TryClaim(out _, out _));
        }
        for (var i = 0; i < requests; i++) Assert.True(channel.TrySubmitQuery("queued"u8, out _));

        var outstanding = (ulong)(replies + NeedleHost.MaxBatchCeiling + requests);
        var cancelledThrough = outstanding / 2;
        for (ulong ticket = 0; ticket < cancelledThrough; ticket++) channel.Cancel(ticket);
        for (ulong ticket = 0; ticket < outstanding; ticket++)
            Assert.Equal(ticket < cancelledThrough, channel.IsCancelled(ticket));
    }

    [Fact]
    public void ConcurrentCancellationCannotFollowAReusedSlot()
    {
        using var storage = new DisposableChannel(NeedleChannel.Allocate(2, 2));
        var channel = storage.Channel;
        NeedleChannel.ComputeLayout(2, 2, out _, out _, out var slots, out _);
        using var started = new ManualResetEventSlim();
        using var stop = new CancellationTokenSource();
        var retiring = 0L;
        var canceller = new Thread(() =>
        {
            started.Set();
            while (!stop.IsCancellationRequested)
                channel.Cancel((ulong)Volatile.Read(ref retiring));
        }) { IsBackground = true };
        canceller.Start();
        started.Wait();
        try
        {
            for (ulong i = 0; i < (ulong)slots; i++)
            {
                Assert.True(channel.TrySubmitQuery("old"u8, out _));
                Assert.True(channel.TryClaim(out _, out _));
            }
            for (ulong i = (ulong)slots; i < 50_000; i++)
            {
                var old = i - (ulong)slots;
                Volatile.Write(ref retiring, (long)old);
                Assert.True(channel.TrySubmitQuery("new"u8, out var ticket));
                Assert.Equal(i, ticket);
                channel.Cancel(old);
                channel.Cancel(ticket ^ (1UL << 63));
                Assert.False(channel.IsCancelled(old));
                Assert.False(channel.IsCancelled(ticket));
                Assert.True(channel.TryClaim(out _, out var claimed));
                channel.Cancel(claimed);
                Assert.True(channel.IsCancelled(ticket));
            }
        }
        finally
        {
            stop.Cancel();
            canceller.Join();
        }
    }

    [Fact]
    public void PayloadLongerThanCapacityIsRejected()
    {
        Assert.False(channel.TrySubmitQuery(new byte[ChannelLimits.QueryCapacity + 1], out var ticket));
        Assert.Equal(0UL, ticket);
    }

    [Fact]
    public unsafe void SubmitClaimPublishAndReceiveAllocateNothing()
    {
        for (var i = 0; i < 1_000; i++) Assert.True(RoundTrip(i));

        var before = GC.GetAllocatedBytesForCurrentThread();
        var ok = true;
        for (var i = 0; i < 10_000; i++) ok &= RoundTrip(i);
        Assert.Equal(before, GC.GetAllocatedBytesForCurrentThread());
        Assert.True(ok);
    }

    bool RoundTrip(int sequence)
    {
        Span<byte> payload = stackalloc byte[8];
        BinaryPrimitives.WriteInt64LittleEndian(payload, sequence);
        if (!channel.TrySubmitQuery(payload, out _)) return false;
        if (!channel.TryClaim(out var request, out var ticket)) return false;
        if (sequence != BinaryPrimitives.ReadInt64LittleEndian(Utf8.AsSpan(ref request.Utf8, request.Utf8Length))) return false;

        ChannelReply reply = default;
        reply.Ticket = ticket;
        if (!channel.TryPublishReply(in reply)) return false;
        if (!channel.TryReceive(out var received)) return false;
        return ticket == received.Ticket;
    }

    [Fact]
    public void ChannelStructsCarryNoManagedReferences()
    {
        Assert.False(RuntimeHelpers.IsReferenceOrContainsReferences<ChannelRequest>());
        Assert.False(RuntimeHelpers.IsReferenceOrContainsReferences<ChannelReply>());
        Assert.False(RuntimeHelpers.IsReferenceOrContainsReferences<NeedleChannel>());
        Assert.False(RuntimeHelpers.IsReferenceOrContainsReferences<Reply>());
        Assert.False(RuntimeHelpers.IsReferenceOrContainsReferences<QueryUtf8>());
        Assert.False(RuntimeHelpers.IsReferenceOrContainsReferences<CallsUtf8>());
        Assert.False(RuntimeHelpers.IsReferenceOrContainsReferences<TextUtf8>());

        var visited = new HashSet<Type>();
        foreach (var type in new[] { typeof(ChannelRequest), typeof(ChannelReply), typeof(NeedleChannel), typeof(Reply), typeof(QueryUtf8), typeof(CallsUtf8), typeof(TextUtf8) })
            AssertUnmanaged(type, visited);
    }

    static void AssertUnmanaged(Type type, HashSet<Type> visited)
    {
        if (!visited.Add(type)) return;
        Assert.True(type.IsValueType || type.IsPointer, $"{type.Name} must be unmanaged");
        if (type.IsPrimitive || type.IsEnum || type.IsPointer) return;
        foreach (var field in type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
            AssertUnmanaged(field.FieldType, visited);
    }

    [Fact]
    public void HostServesRealToolCallsThroughTheChannelAndShutsDownWithPendingWork()
    {
        Assets.Require();
        using var host = new NeedleHost();
        var channel = host.Start(new HostOptions
        {
            ModelPath = Assets.Model,
            ToolsJson = File.ReadAllText(Assets.Tools),
            Session = new NeedleOptions { Threads = 2 },
        });

        Assert.True(channel.TrySubmitQuery("what's it like in Lagos right now?"u8, out var queryTicket));
        Assert.True(WaitForReply(channel, queryTicket, out var call));
        Assert.Equal(ReplyStatus.Called, call.Reply.Status);
        Assert.Equal(1, call.Reply.CallCount);
        var calls = Encoding.UTF8.GetString(Utf8.AsSpan(ref call.Calls, call.Reply.Utf8Length));
        Assert.Contains("get_weather", calls);

        Assert.True(channel.TrySubmitToolResult("{\"city\":\"Lagos\",\"temp_c\":27,\"sky\":\"clear\"}"u8, out var resultTicket));
        Assert.True(WaitForReply(channel, resultTicket, out var answered));
        Assert.Equal(ReplyStatus.Responded, answered.Reply.Status);
        Assert.Equal(0, answered.Reply.CallCount);
        Assert.True(answered.Reply.ResponseLength > 0);
        var response = Encoding.UTF8.GetString(Utf8.AsSpan(ref answered.Response, answered.Reply.ResponseLength));
        Assert.Contains("27", response);

        Assert.True(channel.TrySubmitQuery("set a timer for 12 minutes"u8, out _));
        host.Cancel(queryTicket);
        host.Dispose();
        Assert.Throws<InvalidOperationException>(() => _ = host.Start(default));
    }

    [Fact]
    public unsafe void HostCancellationDuringTurnEntryIsNotCleared()
    {
        using var host = new NeedleHost();
        var channel = host.Start(new HostOptions { ModelPath = Assets.Model, ToolsJson = File.ReadAllText(Assets.Tools) });
        var runnerField = typeof(NeedleHost).GetField("runner", BindingFlags.Instance | BindingFlags.NonPublic)!;
        var installed = (Delegate)runnerField.GetValue(host)!;
        var original = installed.Method.CreateDelegate<TestRunner>(host);
        ulong cancelled = 0;
        Reply CancelFirst(ref ChannelRequest request, byte* scratch)
        {
            host.Cancel(cancelled);
            return original(ref request, scratch);
        }
        TestRunner wrapper = CancelFirst;
        runnerField.SetValue(host, wrapper.Method.CreateDelegate(runnerField.FieldType, wrapper.Target));

        var request = new ChannelRequest { Kind = ChannelRequestKind.Query };
        var query = "what's it like in Lagos right now?"u8;
        request.Utf8Length = query.Length;
        query.CopyTo(Utf8.AsSpan(ref request.Utf8, query.Length));
        Assert.True(channel.TryEnqueueSilent(in request, out cancelled));
        channel.Wake();
        Assert.True(WaitForReply(channel, cancelled, out var reply));
        Assert.Equal(ReplyStatus.Cancelled, reply.Reply.Status);
    }

    unsafe delegate Reply TestRunner(ref ChannelRequest request, byte* scratch);

    [Fact]
    public void HostSubmitWakeAndReceiveAllocateNothingOnTheCallerThread()
    {
        Assets.Require();
        using var host = new NeedleHost();
        var channel = host.Start(new HostOptions { ModelPath = Assets.Model, ToolsJson = File.ReadAllText(Assets.Tools) });
        Thread.Sleep(200);

        var requests = 16;
        Span<ulong> tickets = stackalloc ulong[requests];
        var before = GC.GetAllocatedBytesForCurrentThread();
        var submitted = true;
        for (var i = 0; i < requests; i++)
        {
            submitted &= channel.TrySubmitQuery("ping"u8, out tickets[i]);
            host.Cancel(tickets[i]);
        }
        Assert.Equal(before, GC.GetAllocatedBytesForCurrentThread());
        Assert.True(submitted);

        var spin = new SpinWait();
        var received = 0;
        var ordered = true;
        var statuses = true;
        var receiveBefore = GC.GetAllocatedBytesForCurrentThread();
        while (received < requests)
        {
            if (channel.TryReceive(out var reply))
            {
                ordered &= tickets[received] == reply.Ticket;
                statuses &= reply.Reply.Status is ReplyStatus.Cancelled or ReplyStatus.Called;
                received++;
            }
            else spin.SpinOnce();
        }
        Assert.Equal(receiveBefore, GC.GetAllocatedBytesForCurrentThread());
        Assert.True(ordered);
        Assert.True(statuses);
    }

    static bool WaitForReply(NeedleChannel channel, ulong ticket, out ChannelReply reply)
    {
        var deadline = Environment.TickCount64 + 120_000;
        var spin = new SpinWait();
        while (Environment.TickCount64 < deadline)
        {
            if (channel.TryReceive(out reply) && reply.Ticket == ticket) return true;
            spin.SpinOnce();
        }
        reply = default;
        return false;
    }
}
