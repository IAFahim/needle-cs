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

    [Fact]
    public unsafe void ReservedRequestHoldsLaterRequestsUntilItIsPublished()
    {
        using var storage = new DisposableChannel(NeedleChannel.Allocate(4, 4));
        var channel = storage.Channel;
        using var reserved = new ManualResetEventSlim();
        using var publish = new ManualResetEventSlim();
        var reservedFirst = false;
        var submittedSecond = false;
        long firstPosition = -1;
        ulong fourth = 0;
        var firstProducer = new Thread(() =>
        {
            var cell = RingOps.TryReserve<ChannelRequest>(channel.requests, out firstPosition);
            reservedFirst = cell != null;
            reserved.Set();
            if (!reservedFirst) return;
            publish.Wait();
            var request = new ChannelRequest { Utf8Length = 2 };
            "A1"u8.CopyTo(Utf8.AsSpan(ref request.Utf8, request.Utf8Length));
            RingOps.Publish(cell, in request, firstPosition, channel.cancelSlots, channel.cancelMask);
            submittedSecond = channel.TrySubmitQuery("A2"u8, out fourth);
        });
        firstProducer.Start();
        ulong second, third;
        try
        {
            Assert.True(reserved.Wait(TimeSpan.FromMinutes(1)));
            Assert.True(reservedFirst);
            Assert.True(channel.TrySubmitQuery("B1"u8, out second));
            Assert.True(channel.TrySubmitQuery("B2"u8, out third));
            Assert.False(channel.HasPendingRequest);
            Assert.False(channel.TryClaim(out _, out _));
        }
        finally
        {
            publish.Set();
            firstProducer.Join();
        }

        Assert.True(submittedSecond);
        AssertClaim(channel, (ulong)firstPosition, "A1"u8);
        AssertClaim(channel, second, "B1"u8);
        AssertClaim(channel, third, "B2"u8);
        AssertClaim(channel, fourth, "A2"u8);
        Assert.False(channel.TryClaim(out _, out _));
    }

    static void AssertClaim(NeedleChannel channel, ulong expectedTicket, ReadOnlySpan<byte> expectedPayload)
    {
        Assert.True(channel.TryClaim(out var request, out var ticket));
        Assert.Equal(expectedTicket, ticket);
        Assert.True(expectedPayload.SequenceEqual(Utf8.AsSpan(ref request.Utf8, request.Utf8Length)));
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

    static string WorkerLabel(int worker, int consumers) =>
        worker < consumers ? $"consumer[{worker}]" : $"producer[{worker - consumers}]";

    static string WorkerStallReport(int worker, int consumers, int capacity, int total, int remaining, long milliseconds)
    {
        var waiting = WorkerLabel(worker, consumers);
        var state = remaining == 0 ? "all tickets received, waiting for worker shutdown" : "no ticket progress observed";
        return $"{state} for {milliseconds} ms: waiting={waiting}, capacity={capacity}, received={total - remaining}/{total}, remaining={remaining}";
    }

    [Theory]
    [InlineData(2, 1, 32_768, 15_382, 60_100, "no ticket progress observed for 60100 ms: waiting=consumer[2], capacity=1, received=17386/32768, remaining=15382")]
    [InlineData(5, 256, 1_048_576, 0, 60_029, "all tickets received, waiting for worker shutdown for 60029 ms: waiting=producer[1], capacity=256, received=1048576/1048576, remaining=0")]
    public void WorkerStallReportDistinguishesPendingTicketsFromWorkerExit(int worker, int capacity, int total, int remaining, long milliseconds, string expected) =>
        Assert.Equal(expected, WorkerStallReport(worker, 4, capacity, total, remaining, milliseconds));

    static unsafe string WithRequestRingSample(string report, NeedleChannel channel)
    {
        var requests = channel.requests;
        if (requests->Mask != 1) return report;
        var first = ReadTwoCellRequestRing(requests);
        Thread.MemoryBarrier();
        var second = ReadTwoCellRequestRing(requests);
        var reads = first == second ? "equal" : "changed";
        return $"{report}; request ring cells=2 (enqueue,dequeue,sequence0,sequence1): first={first}, second={second}, reads={reads}";
    }

    static unsafe (long, long, long, long) ReadTwoCellRequestRing(RingOps.Header* requests)
    {
        var cells = RingOps.Cells<ChannelRequest>(requests);
        return (Volatile.Read(ref requests->Cursors.Enqueue), Volatile.Read(ref requests->Cursors.Dequeue),
            Volatile.Read(ref cells[0].Sequence), Volatile.Read(ref cells[1].Sequence));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    public void TimeoutReceiptSamplesBothSequencesOnlyForTwoCellRequestRings(int requestedCapacity)
    {
        using var storage = new DisposableChannel(NeedleChannel.Allocate(requestedCapacity, requestedCapacity));
        var sample = storage.Channel;
        Assert.True(sample.TrySubmitQuery("A"u8, out _));
        Assert.True(sample.TrySubmitQuery("B"u8, out _));
        var report = WorkerStallReport(0, 4, requestedCapacity, 32_768, 32_768, 60_000);
        var expected = requestedCapacity <= 2
            ? report + "; request ring cells=2 (enqueue,dequeue,sequence0,sequence1): first=(2, 0, 1, 2), second=(2, 0, 1, 2), reads=equal"
            : report;
        Assert.Equal(expected, WithRequestRingSample(report, sample));
    }

    static string WithWorkerStates(string report, Thread[] workers, int consumers)
    {
        try
        {
            var text = new StringBuilder(report).Append("; sampled managed threads:");
            for (var i = 0; i < workers.Length; i++)
                text.Append($" {WorkerLabel(i, consumers)}#{workers[i].ManagedThreadId}={workers[i].ThreadState};");
            return text.ToString();
        }
        catch (Exception error)
        {
            return $"{report}; worker sample unavailable: {error.GetType().Name}";
        }
    }

    static void AssertWorkersSucceeded(string? failure)
    {
        if (failure != null) Assert.Fail(failure);
    }

    [Fact]
    public void WorkerFailureKeepsTheEntireStallReport()
    {
        var consumer = new Thread(static () => { });
        var producer = new Thread(static () => { });
        var report = WorkerStallReport(0, 1, 1, 32_768, 8_192, 60_001);
        var sample = WithWorkerStates(report, [consumer, producer], 1);
        var error = Assert.Throws<Xunit.Sdk.FailException>(() => AssertWorkersSucceeded(sample));
        Assert.Equal($"{report}; sampled managed threads: consumer[0]#{consumer.ManagedThreadId}=Unstarted; producer[0]#{producer.ManagedThreadId}=Unstarted;", error.Message);
    }

    static string WithStallSamples(string report, NeedleChannel channel, Thread[] workers, int consumers, ref int remaining, Action? afterSample = null)
    {
        var ring = WithRequestRingSample(report, channel);
        var sample = WithWorkerStates(ring, workers, consumers);
        afterSample?.Invoke();
        return $"{sample} remainingAfterSample={Volatile.Read(ref remaining)}";
    }

    [Fact]
    public void StallReportPreservesExpiryWhenTheLastClaimIsCreditedDuringSampling()
    {
        using var storage = new DisposableChannel(NeedleChannel.Allocate(1, 1));
        var sample = storage.Channel;
        Assert.True(sample.TrySubmitQuery("A"u8, out _));
        AssertClaim(sample, 0, "A"u8);
        var remaining = 1;
        var report = WorkerStallReport(0, 1, 1, 1, remaining, 60_000);
        Thread[] workers = [new Thread(static () => { }), new Thread(static () => { })];
        var receipt = WithStallSamples(report, sample, workers, 1, ref remaining, () => Interlocked.Decrement(ref remaining));
        var error = Assert.Throws<Xunit.Sdk.FailException>(() => AssertWorkersSucceeded(receipt));
        Assert.Equal($"{WithWorkerStates(WithRequestRingSample(report, sample), workers, 1)} remainingAfterSample=0", error.Message);
    }

    [Theory]
    [InlineData(256, 262_144)]
    [InlineData(1, 8_192)]
    public void MultipleProducersAndConsumersLoseNoTickets(int capacity, int perProducer)
    {
        const int producers = 4, consumers = 4;
        const int stallMilliseconds = 60_000;
        var stress = NeedleChannel.Allocate(capacity, capacity);
        var threads = new Thread[consumers + producers];
        var started = 0;
        var stop = new WorkerStop();
        Exception? error = null;
        try
        {
            var total = producers * perProducer;
            var remaining = total;
            var submittedTickets = new ulong[total];
            var claimedTickets = new long[total];
            var tickets = new int[total];
            string? failure = null;

            void Fail(string message)
            {
                Interlocked.CompareExchange(ref failure, message, null);
                stop.Request();
            }

            for (var p = 0; p < producers; p++)
            {
                var producer = p;
                threads[consumers + p] = new Thread(() =>
                {
                    try
                    {
                        var spin = new SpinWait();
                        Span<byte> payload = stackalloc byte[12];
                        for (long seq = 1; seq <= perProducer; seq++)
                        {
                            BinaryPrimitives.WriteInt32LittleEndian(payload, producer);
                            BinaryPrimitives.WriteInt64LittleEndian(payload.Slice(4), seq);
                            ulong ticket;
                            for (;;)
                            {
                                if (stop.IsRequested) return;
                                if (stress.TrySubmitQuery(payload, out ticket)) break;
                                spin.SpinOnce(-1);
                            }
                            submittedTickets[producer * perProducer + (int)(seq - 1)] = ticket;
                            spin.Reset();
                        }
                    }
                    catch (Exception e) { Fail(e.ToString()); }
                }) { IsBackground = true };
            }

            for (var c = 0; c < consumers; c++)
            {
                threads[c] = new Thread(() =>
                {
                    try
                    {
                        var spin = new SpinWait();
                        while (!stop.IsRequested && Volatile.Read(ref remaining) != 0)
                        {
                            if (!stress.TryClaim(out var request, out var ticket))
                            {
                                spin.SpinOnce(-1);
                                continue;
                            }

                            var payload = Utf8.AsSpan(ref request.Utf8, request.Utf8Length);
                            var producer = BinaryPrimitives.ReadInt32LittleEndian(payload);
                            var seq = BinaryPrimitives.ReadInt64LittleEndian(payload.Slice(4));
                            if ((uint)producer >= producers || seq < 1 || seq > perProducer ||
                                ticket >= (ulong)total)
                            {
                                Fail($"invalid ticket {ticket}, producer {producer}, sequence {seq}");
                                return;
                            }
                            var index = producer * perProducer + (int)(seq - 1);
                            if (Interlocked.Exchange(ref claimedTickets[index], (long)ticket + 1) != 0 ||
                                Interlocked.Exchange(ref tickets[(int)ticket], 1) != 0)
                            {
                                Fail($"duplicate ticket {ticket} or producer {producer} sequence {seq}");
                                return;
                            }
                            Interlocked.Decrement(ref remaining);
                            spin.Reset();
                        }
                    }
                    catch (Exception e) { Fail(e.ToString()); }
                }) { IsBackground = true };
            }

            for (; started < threads.Length; started++) threads[started].Start();
            var lastRemaining = total;
            var lastProgress = Environment.TickCount64;
            for (var worker = 0; worker < threads.Length; worker++)
            {
                while (!stop.IsRequested && !threads[worker].Join(100))
                {
                    var currentRemaining = Volatile.Read(ref remaining);
                    var now = Environment.TickCount64;
                    if (currentRemaining != lastRemaining)
                    {
                        lastRemaining = currentRemaining;
                        lastProgress = now;
                    }
                    var stalledFor = now - lastProgress;
                    if (stalledFor >= stallMilliseconds)
                    {
                        var report = WorkerStallReport(worker, consumers, capacity, total, lastRemaining, stalledFor);
                        Fail(WithStallSamples(report, stress, threads, consumers, ref remaining));
                    }
                }
            }

            AssertWorkersSucceeded(Volatile.Read(ref failure));
            Assert.Equal(0, Volatile.Read(ref remaining));
            for (var index = 0; index < total; index++)
                Assert.Equal((long)submittedTickets[index] + 1, claimedTickets[index]);
            Assert.False(stress.TryClaim(out _, out _));
        }
        catch (Exception e)
        {
            error = e;
            throw;
        }
        finally
        {
            if (!StopJoinAndRelease(stop, threads, started, stress.Free, WorkerJoinTimeoutMilliseconds))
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
    public void SubmitClaimPublishAndReceiveAllocateNothing()
    {
        var warmed = false;
        var measured = false;
        var allocated = -1L;
        var controlBytes = 0L;
        Exception? workerError = null;
        var worker = new Thread(() =>
        {
            try
            {
                (warmed, _) = MeasureRoundTrips();
                (measured, allocated) = MeasureRoundTrips();
                controlBytes = MeasureKnownAllocation();
            }
            catch (Exception e) { workerError = e; }
        });
        worker.UnsafeStart();
        worker.Join();

        Assert.Null(workerError);
        Assert.True(warmed);
        Assert.True(measured);
        Assert.Equal(0L, allocated);
        Assert.True(controlBytes >= 1024, $"allocation counter reported {controlBytes} bytes for a 1024-byte array");
    }

    static long MeasureKnownAllocation()
    {
        var before = GC.GetAllocatedBytesForCurrentThread();
        var control = AllocateCounterControl();
        var allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        GC.KeepAlive(control);
        return allocated;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static byte[] AllocateCounterControl() => new byte[1024];

    (bool Complete, long AllocatedBytes) MeasureRoundTrips()
    {
        var before = GC.GetAllocatedBytesForCurrentThread();
        var ok = true;
        for (var i = 0; i < 10_000; i++) ok &= RoundTrip(i);
        return (ok, GC.GetAllocatedBytesForCurrentThread() - before);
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
        var controlBytes = MeasureKnownAllocation();
        Assert.True(controlBytes >= 1024, $"allocation counter reported {controlBytes} bytes for a 1024-byte array");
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
