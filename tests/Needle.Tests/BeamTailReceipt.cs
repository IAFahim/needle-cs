#if NEEDLE_BEAM_TRACE
using System;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Xunit.Abstractions;

namespace Needle.Tests;

sealed class BeamTailReceipt(ITestOutputHelper output)
{
    const int Limit = 128;

    public void Attach(Whistle whistle)
    {
        whistle.TraceCross = Cross;
        whistle.TraceParents = Parent;
        whistle.TraceRank = Rank;
        whistle.TracePrune = Prune;
    }

    static string Hash<T>(ReadOnlySpan<T> data) where T : unmanaged =>
        Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(data)));

    void Cross(ReadOnlySpan<sbyte> keys, ReadOnlySpan<float> keyScales, ReadOnlySpan<sbyte> values, ReadOnlySpan<float> valueScales) =>
        output.WriteLine($"NEEDLE_BEAM_TAIL cross {Hash(keys)} {Hash(keyScales)} {Hash(values)} {Hash(valueScales)}");

    void Parent(int step, ReadOnlySpan<int> history, ReadOnlySpan<float> logits, ReadOnlySpan<int> ids, ReadOnlySpan<float> scores, float carry)
    {
        if (step >= Limit) return;
        var lineage = Hash(history);
        output.WriteLine($"NEEDLE_BEAM_TAIL {step:D3} logits {lineage} {Hash(logits)}");
        Span<int> bits = stackalloc int[13];
        bits[0] = BitConverter.SingleToInt32Bits(carry);
        ids.CopyTo(bits[1..]);
        MemoryMarshal.Cast<float, int>(scores).CopyTo(bits[7..]);
        output.WriteLine($"NEEDLE_BEAM_TAIL {step:D3} top {lineage} {Hash<int>(bits)}");
    }

    void Rank(int step, ReadOnlySpan<Whistle.BeamCandidate> rows)
    {
        if (step >= Limit) return;
        Span<int> bits = stackalloc int[rows.Length * 3];
        for (var i = 0; i < rows.Length; i++)
        {
            bits[i * 3] = rows[i].Parent;
            bits[i * 3 + 1] = rows[i].Token;
            bits[i * 3 + 2] = BitConverter.SingleToInt32Bits(rows[i].Score);
        }
        output.WriteLine($"NEEDLE_BEAM_TAIL {step:D3} rank {Hash<int>(bits)}");
    }

    void Prune(int step, int kept, int finished, float bestFinished, float bestLive, ReadOnlySpan<int> winner, int stop)
    {
        if (step >= Limit) return;
        Span<int> bits = stackalloc int[] { kept, finished, BitConverter.SingleToInt32Bits(bestFinished), BitConverter.SingleToInt32Bits(bestLive), stop };
        output.WriteLine($"NEEDLE_BEAM_TAIL {step:D3} prune {Hash(winner)} {Hash<int>(bits)}");
        if (stop != 0 || step == Limit - 1)
            output.WriteLine($"NEEDLE_BEAM_TAIL end {step + 1} {stop}");
    }
}
#endif
