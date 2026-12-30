using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;

namespace Needle;

public enum ChannelRequestKind : byte
{
    Query = 0,
    ToolResult = 1,
}

public static class ChannelLimits
{
    public const int QueryCapacity = 512;
    public const int CallsCapacity = 1024;
    public const int TextCapacity = 2048;
}

#if NET10_0_OR_GREATER
[InlineArray(ChannelLimits.QueryCapacity)]
public struct QueryUtf8
{
    private byte e;
}

[InlineArray(ChannelLimits.CallsCapacity)]
public struct CallsUtf8
{
    private byte e;
}

[InlineArray(ChannelLimits.TextCapacity)]
public struct TextUtf8
{
    private byte e;
}
#else
public unsafe struct QueryUtf8
{
    public fixed byte e[ChannelLimits.QueryCapacity];
    public byte this[int index] { get => e[index]; set => e[index] = value; }
}

public unsafe struct CallsUtf8
{
    public fixed byte e[ChannelLimits.CallsCapacity];
    public byte this[int index] { get => e[index]; set => e[index] = value; }
}

public unsafe struct TextUtf8
{
    public fixed byte e[ChannelLimits.TextCapacity];
    public byte this[int index] { get => e[index]; set => e[index] = value; }
}
#endif

public static unsafe class Utf8
{
    public static Span<byte> AsSpan(ref QueryUtf8 payload, int length)
    {
        if ((uint)length > ChannelLimits.QueryCapacity) throw new ArgumentOutOfRangeException(nameof(length));
#if NET10_0_OR_GREATER
        return MemoryMarshal.CreateSpan(ref payload[0], length);
#else
        fixed (byte* p = payload.e) return new Span<byte>(p, length);
#endif
    }

    public static Span<byte> AsSpan(ref CallsUtf8 payload, int length)
    {
        if ((uint)length > ChannelLimits.CallsCapacity) throw new ArgumentOutOfRangeException(nameof(length));
#if NET10_0_OR_GREATER
        return MemoryMarshal.CreateSpan(ref payload[0], length);
#else
        fixed (byte* p = payload.e) return new Span<byte>(p, length);
#endif
    }

    public static Span<byte> AsSpan(ref TextUtf8 payload, int length)
    {
        if ((uint)length > ChannelLimits.TextCapacity) throw new ArgumentOutOfRangeException(nameof(length));
#if NET10_0_OR_GREATER
        return MemoryMarshal.CreateSpan(ref payload[0], length);
#else
        fixed (byte* p = payload.e) return new Span<byte>(p, length);
#endif
    }
}

public struct ChannelRequest
{
    public ChannelRequestKind Kind;
    public int Utf8Length;
    public QueryUtf8 Utf8;
}

public struct ChannelReply
{
    public ulong Ticket;
    public Reply Reply;
    public CallsUtf8 Calls;
    public TextUtf8 Reasoning;
    public TextUtf8 Response;
}

internal static unsafe class RingOps
{
    [StructLayout(LayoutKind.Explicit, Size = 256)]
    internal struct Cursors
    {
        [FieldOffset(0)] internal long Enqueue;
        [FieldOffset(128)] internal long Dequeue;
    }

    internal struct Header
    {
        internal Cursors Cursors;
        internal long Mask;
    }

    internal struct Cell<T> where T : unmanaged
    {
        internal long Sequence;
        internal T Slot;
    }

    internal static Cell<T>* Cells<T>(Header* header) where T : unmanaged => (Cell<T>*)(header + 1);

    internal static void Initialize<T>(Header* header, int capacity) where T : unmanaged
    {
        header->Mask = capacity - 1;
        var cells = Cells<T>(header);
        for (long i = 0; i < capacity; i++) Volatile.Write(ref cells[i].Sequence, i);
        Volatile.Write(ref header->Cursors.Enqueue, 0L);
        Volatile.Write(ref header->Cursors.Dequeue, 0L);
    }

    internal static bool TryEnqueue<T>(Header* header, in T slot, out long position) where T : unmanaged =>
        TryEnqueue(header, in slot, out position, null, 0);

    internal static bool TryEnqueue<T>(Header* header, in T slot, out long position, long* cancelSlots, int cancelMask) where T : unmanaged
    {
        var target = TryReserve<T>(header, out position);
        if (target == null) return false;
        Publish(target, in slot, position, cancelSlots, cancelMask);
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Cell<T>* TryReserve<T>(Header* header, out long position) where T : unmanaged
    {
        var cells = Cells<T>(header);
        for (;;)
        {
            var pos = Volatile.Read(ref header->Cursors.Enqueue);
            var cell = cells + (pos & header->Mask);
            var difference = Volatile.Read(ref cell->Sequence) - pos;
            if (difference == 0)
            {
                if (Interlocked.CompareExchange(ref header->Cursors.Enqueue, pos + 1, pos) == pos)
                {
                    position = pos;
                    return cell;
                }
            }
            else if (difference < 0)
            {
                position = 0;
                return null;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Publish<T>(Cell<T>* target, in T slot, long position, long* cancelSlots, int cancelMask) where T : unmanaged
    {
        if (cancelSlots != null)
            Volatile.Write(ref cancelSlots[position & cancelMask], NeedleChannel.CancelGeneration((ulong)position, cancelMask));
        target->Slot = slot;
        Volatile.Write(ref target->Sequence, position + 1);
    }

    internal static bool TryDequeue<T>(Header* header, out T slot, out long position) where T : unmanaged
    {
        slot = default;
        var cells = Cells<T>(header);
        long pos;
        for (;;)
        {
            pos = Volatile.Read(ref header->Cursors.Dequeue);
            var cell = cells + (pos & header->Mask);
            var difference = Volatile.Read(ref cell->Sequence) - (pos + 1);
            if (difference == 0)
            {
                if (Interlocked.CompareExchange(ref header->Cursors.Dequeue, pos + 1, pos) == pos)
                {
                    slot = cell->Slot;
                    Volatile.Write(ref cell->Sequence, pos + header->Mask + 1);
                    position = pos;
                    return true;
                }
            }
            else if (difference < 0)
            {
                position = 0;
                return false;
            }
        }
    }

    internal static bool HasItems<T>(Header* header) where T : unmanaged
    {
        var pos = Volatile.Read(ref header->Cursors.Dequeue);
        var cell = Cells<T>(header) + (pos & header->Mask);
        return Volatile.Read(ref cell->Sequence) == pos + 1;
    }
}

public readonly unsafe struct NeedleChannel
{
    public const int DefaultCapacity = 64;

    const int SharedOffset = 8;
    const int RequestCellsOffset = 16;
    const int ReplyCellsOffset = 24;
    const int CancelSlotsOffset = 32;
    const int MagicOffset = 40;
    const long PreviousBlockMagic = 0x31304E48434C444EL;
    const long BlockMagic = 0x32304E48434C444EL;
    const long Cancelled = 1L;
    const long GenerationPublished = 2L;
    const int MaxCells = 1 << 30;

    const int SleepingOffset = 0;
    const int WakeFunctionOffset = 128;
    const int WakeStateOffset = 136;
    const int RequestHeaderOffset = 256;

    internal readonly byte* block;
    internal readonly long* sleeping;
    internal readonly RingOps.Header* requests;
    internal readonly RingOps.Header* replies;
    internal readonly long* cancelSlots;
    internal readonly int cancelMask;

    NeedleChannel(byte* block, long* sleeping, RingOps.Header* requests, RingOps.Header* replies, long* cancelSlots, int cancelMask)
    {
        this.block = block;
        this.sleeping = sleeping;
        this.requests = requests;
        this.replies = replies;
        this.cancelSlots = cancelSlots;
        this.cancelMask = cancelMask;
    }
    internal static void ComputeLayout(int requestCapacity, int replyCapacity, out int requestCells, out int replyCells, out int cancelCells, out int total)
    {
        if (requestCapacity > MaxCells) throw new ArgumentOutOfRangeException(nameof(requestCapacity), $"at most {MaxCells} requests");
        if (replyCapacity > MaxCells) throw new ArgumentOutOfRangeException(nameof(replyCapacity), $"at most {MaxCells} replies");
        requestCells = (int)PowerOfTwo(requestCapacity);
        replyCells = (int)PowerOfTwo(replyCapacity);
        var slots = RequiredCancelCells(requestCells, replyCells);
        var bytes = LayoutBytes(requestCells, replyCells, slots);
        if (bytes > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(replyCapacity), $"{requestCapacity} requests and {replyCapacity} replies need {bytes} bytes, more than a channel block can hold");
        cancelCells = (int)slots;
        total = (int)bytes;
    }

    static long RequiredCancelCells(long requestCells, long replyCells) =>
        PowerOfTwo(requestCells + replyCells + NeedleHost.MaxBatchCeiling);

    static long LayoutBytes(int requestCells, int replyCells, long cancelCells) => Align(CancelOffset(requestCells, replyCells) + cancelCells * sizeof(long));

    internal static NeedleChannel InitializeBlock(byte* block, int requestCells, int replyCells, long cancelCells, long shared)
    {
        var requests = (RingOps.Header*)(block + RequestHeaderOffset);
        var replies = (RingOps.Header*)(block + ReplyHeaderOffset(requestCells));
        RingOps.Initialize<ChannelRequest>(requests, requestCells);
        RingOps.Initialize<ChannelReply>(replies, replyCells);
        WriteLayout(block, requestCells, replyCells, cancelCells, shared);
        return Attach(block);
    }

    internal static NeedleChannel Attach(byte* block) => Attach(block, long.MaxValue);

    internal static NeedleChannel Attach(byte* block, long length)
    {
        if (length < MagicOffset + sizeof(long)) throw new InvalidDataException("Not a Needle channel block (too short).");
        if (block == null) throw new ArgumentNullException(nameof(block));
        var magic = Volatile.Read(ref *(long*)(block + MagicOffset));
        if (magic == PreviousBlockMagic)
            throw new InvalidDataException("Needle channel layout version 1 is incompatible with version 2. Recreate the shared channel with matching client and host versions.");
        if (magic != BlockMagic)
            throw new InvalidDataException("Not a Needle channel block (bad magic).");
        var requestCells = Volatile.Read(ref *(long*)(block + RequestCellsOffset));
        var replyCells = Volatile.Read(ref *(long*)(block + ReplyCellsOffset));
        var cancelCells = Volatile.Read(ref *(long*)(block + CancelSlotsOffset));
        if (!ValidRingSize(requestCells) || !ValidRingSize(replyCells) ||
            cancelCells != RequiredCancelCells(requestCells, replyCells) ||
            LayoutBytes((int)requestCells, (int)replyCells, cancelCells) > Math.Min(length, int.MaxValue))
            throw new InvalidDataException("Corrupt Needle channel header.");
        var requests = (RingOps.Header*)(block + RequestHeaderOffset);
        var replies = (RingOps.Header*)(block + ReplyHeaderOffset((int)requestCells));
        if (Volatile.Read(ref requests->Mask) != requestCells - 1 || Volatile.Read(ref replies->Mask) != replyCells - 1)
            throw new InvalidDataException("Corrupt Needle channel ring mask.");
        var cancelSlots = (long*)(block + CancelOffset((int)requestCells, (int)replyCells));
        return new NeedleChannel(block, (long*)(block + SleepingOffset), requests, replies, cancelSlots, (int)cancelCells - 1);
    }

    static bool ValidRingSize(long cells) => cells >= 2 && cells <= MaxCells && (cells & (cells - 1)) == 0;

    public void Free()
    {
        if (block != null) Mem.AlignedFree(block);
    }

    public static NeedleChannel Allocate(int requestCapacity = DefaultCapacity, int replyCapacity = DefaultCapacity)
    {
        ComputeLayout(requestCapacity, replyCapacity, out var requestCells, out var replyCells, out var cancelCells, out var total);
        var block = (byte*)Mem.AlignedAlloc((nuint)total, 64);
        Mem.Clear(block, (nuint)total);
        return InitializeBlock(block, requestCells, replyCells, cancelCells, shared: 0);
    }

    public bool IsShared => block != null && Volatile.Read(ref *(long*)(block + SharedOffset)) != 0;

    internal void SetWake(delegate*<void*, void> wake, void* state)
    {
        Volatile.Write(ref *(nint*)(block + WakeFunctionOffset), (nint)(void*)wake);
        Volatile.Write(ref *(nint*)(block + WakeStateOffset), (nint)state);
    }

    internal void SetSleeping(long value) => Interlocked.Exchange(ref *sleeping, value);

    public bool TrySubmitQuery(ReadOnlySpan<byte> utf8, out ulong ticket)
    {
        fixed (byte* source = utf8) return Submit(source, utf8.Length, ChannelRequestKind.Query, out ticket);
    }

    public bool TrySubmitQuery(byte* utf8, int length, out ulong ticket) => Submit(utf8, length, ChannelRequestKind.Query, out ticket);

    public bool TrySubmitToolResult(ReadOnlySpan<byte> utf8, out ulong ticket)
    {
        fixed (byte* source = utf8) return Submit(source, utf8.Length, ChannelRequestKind.ToolResult, out ticket);
    }

    public bool TrySubmitToolResult(byte* utf8, int length, out ulong ticket) => Submit(utf8, length, ChannelRequestKind.ToolResult, out ticket);

    public bool TrySubmit(in ChannelRequest request, out ulong ticket)
    {
        if (!TryEnqueueSilent(in request, out ticket)) return false;
        SignalWake();
        return true;
    }

    public bool TryEnqueueSilent(in ChannelRequest request, out ulong ticket)
    {
        if (request.Utf8Length < 0 || request.Utf8Length > ChannelLimits.QueryCapacity)
        {
            ticket = 0;
            return false;
        }
        if (!RingOps.TryEnqueue(requests, in request, out var position, cancelSlots, cancelMask))
        {
            ticket = 0;
            return false;
        }
        ticket = (ulong)position;
        return true;
    }

    public bool TrySubmitSilent(byte* utf8, int length, ChannelRequestKind kind, out ulong ticket)
    {
        if (length < 0 || length > ChannelLimits.QueryCapacity)
        {
            ticket = 0;
            return false;
        }
        ChannelRequest request = default;
        request.Kind = kind;
        request.Utf8Length = length;
        for (var i = 0; i < length; i++) request.Utf8[i] = utf8[i];
        return TryEnqueueSilent(in request, out ticket);
    }

    public void Wake() => SignalWake();

    public nint Identity => (nint)block;

    internal bool TryClaim(out ChannelRequest request, out ulong ticket)
    {
        var claimed = RingOps.TryDequeue(requests, out request, out var position);
        ticket = (ulong)position;
        return claimed;
    }

    internal bool TryPublishReply(in ChannelReply reply) => RingOps.TryEnqueue(replies, in reply, out _);

    public bool TryReceive(out ChannelReply reply) => RingOps.TryDequeue(replies, out reply, out _);

    public bool HasPendingRequest => RingOps.HasItems<ChannelRequest>(requests);

    public bool HasCompletedReply => RingOps.HasItems<ChannelReply>(replies);

    public bool IsCancelled(ulong ticket) =>
        Volatile.Read(ref cancelSlots[CancelIndex(ticket)]) == (CancelGeneration(ticket, cancelMask) | Cancelled);

    public void Cancel(ulong ticket)
    {
        var slot = cancelSlots + CancelIndex(ticket);
        var generation = CancelGeneration(ticket, cancelMask);
        var current = Volatile.Read(ref *slot);
        while (current == generation)
        {
            var observed = Interlocked.CompareExchange(ref *slot, generation | Cancelled, current);
            if (observed == current) return;
            current = observed;
        }
    }

    nint CancelIndex(ulong ticket) => (nint)(ticket & (ulong)cancelMask);

    internal static long CancelGeneration(ulong ticket, int cancelMask) =>
        unchecked((long)(ticket & ~(ulong)cancelMask)) | GenerationPublished;

    bool Submit(byte* utf8, int length, ChannelRequestKind kind, out ulong ticket)
    {
        if (length < 0 || length > ChannelLimits.QueryCapacity)
        {
            ticket = 0;
            return false;
        }
        ChannelRequest request = default;
        request.Kind = kind;
        request.Utf8Length = length;
        for (var i = 0; i < length; i++) request.Utf8[i] = utf8[i];
        return TrySubmit(in request, out ticket);
    }

    void SignalWake()
    {
        if (Volatile.Read(ref *(long*)(block + SharedOffset)) != 0) return;
        var function = Volatile.Read(ref *(nint*)(block + WakeFunctionOffset));
        if (function == IntPtr.Zero) return;
        if (Interlocked.CompareExchange(ref *sleeping, 0, 0) == 0) return;
        var state = Volatile.Read(ref *(nint*)(block + WakeStateOffset));
        ((delegate*<void*, void>)(void*)function)((void*)state);
    }

    static void WriteLayout(byte* block, int requestCells, int replyCells, long cancelCells, long shared)
    {
        Volatile.Write(ref *(long*)(block + SharedOffset), shared);
        Volatile.Write(ref *(long*)(block + RequestCellsOffset), (long)requestCells);
        Volatile.Write(ref *(long*)(block + ReplyCellsOffset), (long)replyCells);
        Volatile.Write(ref *(long*)(block + CancelSlotsOffset), cancelCells);
        Volatile.Write(ref *(long*)(block + MagicOffset), BlockMagic);
    }

    static long ReplyHeaderOffset(int requestCells) =>
        Align(RequestHeaderOffset + sizeof(RingOps.Header) + (long)requestCells * sizeof(RingOps.Cell<ChannelRequest>));

    static long CancelOffset(int requestCells, int replyCells) =>
        Align(ReplyHeaderOffset(requestCells) + sizeof(RingOps.Header) + (long)replyCells * sizeof(RingOps.Cell<ChannelReply>));

    static long PowerOfTwo(long requested)
    {
        var capacity = 2L;
        while (capacity < requested) capacity <<= 1;
        return capacity;
    }

    static long Align(long value) => (value + 7) & ~7L;
}
