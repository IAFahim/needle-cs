using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace Needle.NativeAbi;

internal static unsafe class Exports
{
    const int DefaultBudget = 512;
    static readonly object Gate = new();
    static Model? model;
    static NeedleSession? session;
    static string systemText = "", toolText = "";
    static int activeBudget;
    static bool fresh;

    static NeedleSession Open(Model weights, string system, string tools, int budget) =>
        new(weights, tools, new NeedleOptions { System = system, MaxCallTokens = budget, ReasoningBudget = Math.Min(96, budget) });

    [UnmanagedCallersOnly(EntryPoint = "needle_load", CallConvs = [typeof(CallConvCdecl)])]
    internal static int Load(byte* data, ulong length)
    {
        if (data == null || length < ModelInfo.HeaderBytes || length > int.MaxValue) return -1;
        lock (Gate)
        {
            try
            {
                using var stream = new UnmanagedMemoryStream(data, (long)length);
                var next = Model.FromStream(stream);
                if (next.Info.HasAudioHead)
                {
                    next.Dispose();
                    return -1;
                }
                Clear();
                model = next;
                return 0;
            }
            catch (Exception) { return -1; }
        }
    }

    [UnmanagedCallersOnly(EntryPoint = "needle_init", CallConvs = [typeof(CallConvCdecl)])]
    internal static int Init(byte* system, byte* tools, byte* extra)
    {
        if (tools == null || extra != null) return -1;
        lock (Gate)
        {
            if (model == null) return -1;
            try
            {
                var prompt = Marshal.PtrToStringUTF8((nint)system) ?? "";
                var schema = Marshal.PtrToStringUTF8((nint)tools)!;
                var next = Open(model, prompt, schema, DefaultBudget);
                session?.Dispose();
                session = next;
                (systemText, toolText, activeBudget, fresh) = (prompt, schema, DefaultBudget, true);
                return next.ContextUsed;
            }
            catch (Exception) { return -1; }
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct CallV1
    {
        public uint NameOffset, NameBytes, ArgumentsOffset, ArgumentsBytes;
    }

    static CallResult? Decode(byte* query, int budget)
    {
        if (session == null || model == null || budget > model.Info.MaxPositions) return null;
        if (budget != activeBudget)
        {
            if (!fresh) return null;
            var next = Open(model, systemText, toolText, budget);
            session.Dispose();
            session = next;
            activeBudget = budget;
        }
        fresh = false;
        return session.Complete(Marshal.PtrToStringUTF8((nint)query)!);
    }

    [UnmanagedCallersOnly(EntryPoint = "needle_complete", CallConvs = [typeof(CallConvCdecl)])]
    internal static int Complete(byte* query, float* audio, int samples, int budget, byte* output, int capacity)
    {
        if (output == null || capacity < 1) return -1;
        output[0] = 0;
        if (query == null || audio != null || samples != 0 || budget <= 0) return -1;
        lock (Gate)
        {
            try
            {
                var result = Decode(query, budget);
                if (result == null) return -1;
                var json = result.ToJson();
                var count = Encoding.UTF8.GetByteCount(json);
                if (count >= capacity || result.DecodeTokens > budget)
                {
                    Rewind();
                    return -1;
                }
                Encoding.UTF8.GetBytes(json.AsSpan(), new Span<byte>(output, count));
                output[count] = 0;
                return result.Success ? count : -1;
            }
            catch (Exception) { return -1; }
        }
    }

    [UnmanagedCallersOnly(EntryPoint = "needle_cs_complete_calls_v1", CallConvs = [typeof(CallConvCdecl)])]
    internal static int CompleteCallsV1(byte* query, int budget, byte* output, int capacity,
        CallV1* calls, int callCapacity, byte* arena, int arenaCapacity, uint* callsWritten, uint* arenaWritten)
    {
        if (callsWritten != null) *callsWritten = 0;
        if (arenaWritten != null) *arenaWritten = 0;
        if (output == null || capacity < 1) return -1;
        output[0] = 0;
        if (query == null || budget <= 0 || callsWritten == null || arenaWritten == null ||
            callCapacity < 0 || arenaCapacity < 0 || calls == null && callCapacity != 0 ||
            arena == null && arenaCapacity != 0) return -1;
        lock (Gate)
        {
            try
            {
                var result = Decode(query, budget);
                if (result == null) return -1;
                var json = result.ToJson();
                var jsonBytes = Encoding.UTF8.GetByteCount(json);
                var data = result.FunctionCalls;
                long arenaBytes = 0;
                foreach (var call in data)
                    arenaBytes += (long)Encoding.UTF8.GetByteCount(call.Name) + Encoding.UTF8.GetByteCount(call.ArgumentsJson);
                if (jsonBytes >= capacity || result.DecodeTokens > budget || data.Count > callCapacity ||
                    arenaBytes > arenaCapacity)
                {
                    Rewind();
                    return -1;
                }
                Encoding.UTF8.GetBytes(json.AsSpan(), new Span<byte>(output, jsonBytes));
                output[jsonBytes] = 0;
                if (!result.Success) return -1;
                var written = 0;
                for (var i = 0; i < data.Count; i++)
                {
                    calls[i].NameOffset = (uint)written;
                    var name = Encoding.UTF8.GetBytes(data[i].Name.AsSpan(), new Span<byte>(arena + written, arenaCapacity - written));
                    calls[i].NameBytes = (uint)name;
                    written += name;
                    calls[i].ArgumentsOffset = (uint)written;
                    var args = Encoding.UTF8.GetBytes(data[i].ArgumentsJson.AsSpan(), new Span<byte>(arena + written, arenaCapacity - written));
                    calls[i].ArgumentsBytes = (uint)args;
                    written += args;
                }
                *callsWritten = (uint)data.Count;
                *arenaWritten = (uint)written;
                return jsonBytes;
            }
            catch (Exception)
            {
                output[0] = 0;
                Rewind();
                return -1;
            }
        }
    }

    [UnmanagedCallersOnly(EntryPoint = "needle_reset", CallConvs = [typeof(CallConvCdecl)])]
    internal static void Reset()
    {
        try { lock (Gate) Rewind(); }
        catch (Exception) { }
    }

    static void Rewind()
    {
        try
        {
            session?.Reset();
            fresh = true;
        }
        catch (Exception) { Clear(); }
    }

    [UnmanagedCallersOnly(EntryPoint = "needle_cs_unload", CallConvs = [typeof(CallConvCdecl)])]
    internal static void Unload()
    {
        try { lock (Gate) Clear(); }
        catch (Exception) { }
    }

    static void Clear()
    {
        var previousSession = session;
        var previousModel = model;
        session = null;
        model = null;
        (systemText, toolText, activeBudget, fresh) = ("", "", 0, false);
        try
        {
            previousSession?.Dispose();
            previousModel?.Dispose();
        }
        catch (Exception) { }
    }

    [UnmanagedCallersOnly(EntryPoint = "needle_cs_greedy", CallConvs = [typeof(CallConvCdecl)])]
    internal static int Greedy(int* prompt, int count, int* output, int steps)
    {
        if (prompt == null || count < 1 || output == null || steps < 1) return -1;
        lock (Gate)
        {
            if (model == null || (long)count + steps > model.Info.MaxPositions) return -1;
            var input = new ReadOnlySpan<int>(prompt, count);
            foreach (var token in input)
                if ((uint)token >= (uint)model.VocabSize) return -1;
            try
            {
                using var engine = new Engine(model, count + steps);
                engine.Feed(input);
                var ids = new Span<int>(output, steps);
                for (var i = 0; i < ids.Length; i++)
                {
                    ids[i] = engine.Greedy();
                    if (i + 1 < ids.Length) engine.Feed(ids.Slice(i, 1));
                }
                return steps;
            }
            catch (Exception) { return -1; }
        }
    }
}
