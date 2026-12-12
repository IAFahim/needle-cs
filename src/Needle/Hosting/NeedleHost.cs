using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;

namespace Needle;

public readonly struct HostOptions
{
    public string ModelPath { get; init; }
    public string ToolsJson { get; init; }
    public NeedleOptions? Session { get; init; }
    public string? PrimedPrefixPath { get; init; }
    public int RequestCapacity { get; init; }
    public int ReplyCapacity { get; init; }
    public bool StatelessQueries { get; init; }
    public int MaxBatchSize { get; init; }
}

public sealed unsafe class NeedleHost : IDisposable
{
    internal const int MaxBatchCeiling = 16;
    const int LaneBytes = ChannelLimits.CallsCapacity + 2 * ChannelLimits.TextCapacity;

    readonly AutoResetEvent wake = new(false);
    ThreadPolicy policy;
    Model? model;
    NeedleSession? session;
    BatchedSession? batch;
    string batchTools = "";
    NeedleOptions batchOptions = new();
    int lastBatchLane = -1;
    bool typedHost;
    int maxBatch = MaxBatchCeiling;
    Thread? worker;
    NeedleChannel channel;
    Runner runner = null!;
    byte* scratch;
    GCHandle self;
    bool statelessQueries;
    int started;
    int disposed;
    int stopping;

    delegate Reply Runner(ref ChannelRequest request, byte* bottom);

    public NeedleChannel Start(in HostOptions options) => StartCore(in options, Run, typed: false);

    public NeedleChannel StartTyped<TSink, TCommand>(in HostOptions options)
        where TSink : struct, Tools.ICallSink<TCommand>
        where TCommand : unmanaged
    {
        if (sizeof(TCommand) > ChannelLimits.CallsCapacity)
            throw new ArgumentException($"{typeof(TCommand).Name} is {sizeof(TCommand)} bytes, larger than the {ChannelLimits.CallsCapacity}-byte calls buffer of a channel reply", nameof(TCommand));
        return StartCore(in options, RunTyped<TSink, TCommand>, typed: true);
    }

    NeedleChannel StartCore(in HostOptions options, Runner run, bool typed)
    {
        if (Interlocked.Exchange(ref started, 1) != 0 || Volatile.Read(ref disposed) != 0)
            throw new InvalidOperationException("NeedleHost was already started");
        try
        {
            typedHost = typed;
            runner = run;
            statelessQueries = options.StatelessQueries;
            maxBatch = options.MaxBatchSize < 1 ? MaxBatchCeiling : Math.Min(MaxBatchCeiling, options.MaxBatchSize);
            var sessionOptions = options.Session ?? new NeedleOptions();
            if (options.StatelessQueries && !sessionOptions.Stateless)
                sessionOptions = sessionOptions.WithStateless(true);
            batchOptions = sessionOptions;
            batchTools = options.ToolsJson;
            policy = sessionOptions.ResolvedThreading;
            model = Model.Open(options.ModelPath);
            byte[]? primedPrefix = null;
            if (!string.IsNullOrEmpty(options.PrimedPrefixPath))
            {
                if (sessionOptions.AutoDate) throw new ArgumentException("PrimedPrefixPath requires Session.AutoDate == false (plan.md §10.5).");
                primedPrefix = File.ReadAllBytes(options.PrimedPrefixPath);
            }
            session = primedPrefix != null
                ? new NeedleSession(model, options.ToolsJson, primedPrefix, batchOptions)
                : new NeedleSession(model, options.ToolsJson, batchOptions);
            if (!typedHost && batchOptions.Stateless && maxBatch >= 2) CreateBatchSession();
            channel = NeedleChannel.Allocate(
                options.RequestCapacity == 0 ? NeedleChannel.DefaultCapacity : options.RequestCapacity,
                options.ReplyCapacity == 0 ? NeedleChannel.DefaultCapacity : options.ReplyCapacity);
            scratch = (byte*)Mem.AlignedAlloc((nuint)MaxBatchCeiling * (nuint)LaneBytes, 64);
            self = GCHandle.Alloc(this);
            channel.SetWake(&WakeTrampoline, (void*)GCHandle.ToIntPtr(self));
            channel.SetSleeping(1);
            channel.Wake();
            channel.SetSleeping(0);
            wake.WaitOne(0);
            worker = new Thread(Loop) { IsBackground = true, Name = "needle-host" };
            worker.Start();
            return channel;
        }
        catch
        {
            ReleaseNative();
            Interlocked.Exchange(ref started, 0);
            throw;
        }
    }

    public void Cancel(ulong ticket) => channel.Cancel(ticket);

    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;
        Volatile.Write(ref stopping, 1);
        wake.Set();
        worker?.Join();
        ReleaseNative();
        if (self.IsAllocated) self.Free();
        wake.Dispose();
    }

    bool TryProcessBatch()
    {
        Span<ChannelRequest> requests = stackalloc ChannelRequest[MaxBatchCeiling];
        Span<ulong> tickets = stackalloc ulong[MaxBatchCeiling];
        var count = 0;
        while (count < maxBatch && channel.TryClaim(out requests[count], out tickets[count]))
            count++;
        if (count == 0) return false;
        ServeDrain(requests.Slice(0, count), tickets.Slice(0, count));
        return true;
    }

    void ServeDrain(Span<ChannelRequest> requests, Span<ulong> tickets)
    {
        Span<Reply> results = stackalloc Reply[MaxBatchCeiling];
        results.Clear();
        Span<int> queryAt = stackalloc int[MaxBatchCeiling];
        var queries = 0;
        var hasToolResult = false;
        for (var i = 0; i < requests.Length; i++)
        {
            if (channel.IsCancelled(tickets[i]))
            {
                results[i] = CancelledReply();
                continue;
            }
            if (requests[i].Kind == ChannelRequestKind.Query)
                queryAt[queries++] = i;
            else
                hasToolResult = true;
        }
        if (queries >= 2 && !hasToolResult && batch != null)
        {
            RunBatchQueries(queryAt[..queries], requests, tickets, results);
            session!.Reset();
        }
        else
        {
            for (var i = 0; i < requests.Length; i++)
                if (results[i].Status != ReplyStatus.Cancelled)
                    results[i] = RunSingleAt(ref requests[i], tickets[i], Lane(i));
        }
        PublishDrain(tickets, results);
    }

    Reply RunSingleAt(ref ChannelRequest request, ulong ticket, byte* bottom)
    {
        if (channel.IsCancelled(ticket)) return CancelledReply();
        if (request.Kind == ChannelRequestKind.ToolResult && lastBatchLane >= 0)
        {
            batch!.ContinueHostLane(lastBatchLane, RequestBytes(ref request), ticket, channel);
            return BatchReply(lastBatchLane, bottom);
        }
        lastBatchLane = -1;
        session?.SetHostTicket(channel, ticket);
        var result = runner(ref request, bottom);
        return result.Utf8Length > ChannelLimits.CallsCapacity ? result with { Utf8Length = 0 } : result;
    }

    void CreateBatchSession()
    {
        BatchedSession? next = null;
        try
        {
            next = new BatchedSession(model!, batchOptions, maxBatch);
            for (var i = 0; i < maxBatch; i++) next.Open(batchTools);
        }
        catch (Exception)
        {
            next?.Dispose();
            return;
        }
        batch = next;
    }

    void RunBatchQueries(ReadOnlySpan<int> lanes, Span<ChannelRequest> requests, ReadOnlySpan<ulong> tickets, Span<Reply> results)
    {
        var inputs = new byte[lanes.Length][];
        Span<ulong> batchTickets = stackalloc ulong[lanes.Length];
        for (var j = 0; j < lanes.Length; j++)
        {
            inputs[j] = RequestBytes(ref requests[lanes[j]]);
            batchTickets[j] = tickets[lanes[j]];
        }
        batch!.RunHostBatch(inputs, batchTickets, channel);
        lastBatchLane = -1;
        for (var j = 0; j < lanes.Length; j++)
        {
            var reply = BatchReply(j, Lane(lanes[j]));
            results[lanes[j]] = reply;
            if (reply.Status != ReplyStatus.Cancelled) lastBatchLane = j;
        }
    }

    static byte[] RequestBytes(ref ChannelRequest request) =>
        Utf8.AsSpan(ref request.Utf8, Math.Min(request.Utf8Length, ChannelLimits.QueryCapacity)).ToArray();

    Reply BatchReply(int lane, byte* bottom) => batch!.WriteHostReply(lane,
        new Span<byte>(bottom, ChannelLimits.CallsCapacity),
        new Span<byte>(bottom + ChannelLimits.CallsCapacity, ChannelLimits.TextCapacity),
        new Span<byte>(bottom + ChannelLimits.CallsCapacity + ChannelLimits.TextCapacity, ChannelLimits.TextCapacity));

    void PublishDrain(ReadOnlySpan<ulong> tickets, ReadOnlySpan<Reply> results)
    {
        for (var i = 0; i < tickets.Length; i++)
        {
            ChannelReply reply = default;
            reply.Ticket = tickets[i];
            reply.Reply = results[i];
            var bottom = Lane(i);
            new ReadOnlySpan<byte>(bottom, reply.Reply.Utf8Length)
                .CopyTo(Utf8.AsSpan(ref reply.Calls, reply.Reply.Utf8Length));
            new ReadOnlySpan<byte>(bottom + ChannelLimits.CallsCapacity, reply.Reply.ReasoningLength)
                .CopyTo(Utf8.AsSpan(ref reply.Reasoning, reply.Reply.ReasoningLength));
            new ReadOnlySpan<byte>(bottom + ChannelLimits.CallsCapacity + ChannelLimits.TextCapacity, reply.Reply.ResponseLength)
                .CopyTo(Utf8.AsSpan(ref reply.Response, reply.Reply.ResponseLength));
#if NETSTANDARD2_1
            var spin = new Spinner();
#else
            var spin = new SpinWait();
#endif
            while (!channel.TryPublishReply(in reply))
            {
                if (Volatile.Read(ref stopping) != 0) return;
#if NETSTANDARD2_1
                spin.SpinOnce();
#else
                spin.SpinOnce(-1);
#endif
            }
        }
    }

    byte* Lane(int index) => scratch + (nuint)index * (nuint)LaneBytes;

    Reply Run(ref ChannelRequest request, byte* bottom)
    {
        var queryLength = Math.Min(request.Utf8Length, ChannelLimits.QueryCapacity);
        var payload = Utf8.AsSpan(ref request.Utf8, queryLength);
        var calls = new Span<byte>(bottom, ChannelLimits.CallsCapacity);
        var reasoning = new Span<byte>(bottom + ChannelLimits.CallsCapacity, ChannelLimits.TextCapacity);
        var response = new Span<byte>(bottom + ChannelLimits.CallsCapacity + ChannelLimits.TextCapacity, ChannelLimits.TextCapacity);
        if (statelessQueries && request.Kind == ChannelRequestKind.Query) session!.Reset();
        return request.Kind == ChannelRequestKind.ToolResult
            ? session!.CompleteWithToolResult(payload, calls, reasoning, response)
            : session!.Complete(payload, calls, reasoning, response);
    }

    Reply RunTyped<TSink, TCommand>(ref ChannelRequest request, byte* bottom)
        where TSink : struct, Tools.ICallSink<TCommand>
        where TCommand : unmanaged
    {
        var queryLength = Math.Min(request.Utf8Length, ChannelLimits.QueryCapacity);
        var payload = Utf8.AsSpan(ref request.Utf8, queryLength);
        var capacity = Math.Max(1, ChannelLimits.CallsCapacity / sizeof(TCommand));
        var commands = new Span<TCommand>(bottom, capacity);
        var reasoning = new Span<byte>(bottom + ChannelLimits.CallsCapacity, ChannelLimits.TextCapacity);
        var response = new Span<byte>(bottom + ChannelLimits.CallsCapacity + ChannelLimits.TextCapacity, ChannelLimits.TextCapacity);
        var sink = new TSink();
        if (statelessQueries && request.Kind == ChannelRequestKind.Query) session!.Reset();
        var reply = request.Kind == ChannelRequestKind.ToolResult
            ? session!.CompleteWithToolResult(payload, commands, reasoning, response, ref sink)
            : session!.Complete(payload, commands, reasoning, response, ref sink);
        var stored = Math.Min(reply.CallCount, capacity);
        return new Reply(reply.Status, reply.Failure, reply.Flags, reply.Confidence, reply.HeadConfidence,
            reply.DecodeConfidence, stored, stored * sizeof(TCommand), reply.ReasoningLength, reply.ResponseLength,
            reply.PromptTokens, reply.DecodeTokens, reply.PrefillTicks, reply.FirstTokenTicks, reply.ElapsedTicks);
    }

    static Reply CancelledReply() => new(
        ReplyStatus.Cancelled, FailureReason.None, ReplyFlags.None,
        0f, 0f, 0f, 0, 0, 0, 0, 0, 0, 0, 0, 0);

    void Loop()
    {
        // This thread is the team's caller member: every barrier waits for it, so a lowered priority
        // here (Game's BelowNormal) stalls the whole team on a busy machine. Run it like a direct caller.
        var priority = policy.Priority == WorkerPriority.AboveNormal ? WorkerPriority.AboveNormal : WorkerPriority.Normal;
        OsThreads.ConfigureCurrentThread(priority, policy.Placement, -1);
        while (Volatile.Read(ref stopping) == 0)
            if (!TryProcessBatch()) Park();
    }

    void Park()
    {
        channel.SetSleeping(1);
        while (Volatile.Read(ref stopping) == 0 && !channel.HasPendingRequest)
            wake.WaitOne();
        channel.SetSleeping(0);
    }

    static void WakeTrampoline(void* state)
    {
        var host = (NeedleHost)GCHandle.FromIntPtr((nint)state).Target!;
        try
        {
            host.wake.Set();
        }
        catch (ObjectDisposedException)
        {
        }
    }

    void ReleaseNative()
    {
        if (scratch != null)
        {
            Mem.AlignedFree(scratch);
            scratch = null;
        }
        batch?.Dispose();
        batch = null;
        session?.Dispose();
        session = null;
        model?.Dispose();
        model = null;
        if (channel.block != null)
        {
            channel.Free();
            channel = default;
        }
    }
}
