using System;
using System.Collections.Generic;

namespace Needle.Experimental.Peel;

internal sealed class PeelFbank
{
    internal const int SampleRate = 16000, FrameSize = 400, Hop = 160, Fft = 512, Bins = 80;
    internal const int MaxSamples = 30 * SampleRate;
    internal const float EnergyFloor = 1f / 8388608f;
    private readonly float[] window = new float[FrameSize];
    private readonly int[] first = new int[Bins], offset = new int[Bins + 1];
    private readonly float[] weights;
    private readonly PeelKissFft512? exactFft;

    internal PeelFbank(PeelKissFft512? explicitlySelectedExactFft = null)
    {
        exactFft = explicitlySelectedExactFft;
        double factor = 2 * Math.PI / (FrameSize - 1);
        for (int i = 0; i < FrameSize; ++i)
            window[i] = (float)Math.Pow(0.5 - 0.5 * Math.Cos(factor * i), 0.85);

        float low = Mel(20f), high = Mel(7600f);
        float delta = (high - low) / (Bins + 1);
        var coeffs = new List<float>(512);
        for (int j = 0; j < Bins; ++j)
        {
            float left = low + j * delta, center = low + (j + 1) * delta, right = low + (j + 2) * delta;
            offset[j] = coeffs.Count;
            int previous = -1;
            for (int k = 0; k < Fft / 2; ++k)
            {
                float m = Mel((SampleRate / (float)Fft) * k);
                if (m <= left || m >= right) continue;
                float value = m <= center ? (m - left) / (center - left) : (right - m) / (right - center);
                if (previous < 0) first[j] = k;
                else if (k != previous + 1) throw new InvalidOperationException("Unexpected noncontiguous triangle.");
                coeffs.Add(value);
                previous = k;
            }
        }
        offset[Bins] = coeffs.Count;
        weights = coeffs.ToArray();
    }

    private static float Mel(float hz) => 1127f * MathF.Log(1f + hz / 700f);

    internal static int FrameCount(int samples)
    {
        if (samples < 0 || samples > MaxSamples)
            throw new ArgumentOutOfRangeException(nameof(samples));
        return (samples + Hop / 2) / Hop;
    }

    internal int NonzeroWeights => weights.Length;
    internal void CopyWindow(Span<float> target)
    {
        if (target.Length != window.Length) throw new ArgumentException("Window length.");
        window.AsSpan().CopyTo(target);
    }
    internal void CopyDenseMel(Span<float> target)
    {
        const int columns = Fft / 2 + 1;
        if (target.Length != Bins * columns) throw new ArgumentException("Filter shape.");
        target.Clear();
        for (int j = 0; j < Bins; ++j)
        {
            int count = offset[j + 1] - offset[j];
            weights.AsSpan(offset[j], count).CopyTo(target.Slice(j * columns + first[j], count));
        }
    }

    internal sealed class PrefixSession
    {
        private readonly Session session;
        private readonly float[] pcm;
        private readonly float[] features;
        private int samples, rows;
        internal long RowsComputed { get; private set; }
        internal int Samples => samples;
        internal int Rows => rows;
        internal ReadOnlySpan<float> Features => features.AsSpan(0, rows * Bins);
        internal PrefixSession(PeelFbank plan, int sampleCapacity)
        {
            int maxRows = FrameCount(sampleCapacity);
            pcm = new float[sampleCapacity];
            features = new float[maxRows * Bins];
            session = new Session(plan);
        }
        internal void Reset() { samples = rows = 0; RowsComputed = 0; }
        internal int Append(ReadOnlySpan<float> newSamples)
        {
            if (newSamples.Length > pcm.Length - samples)
                throw new ArgumentException("Prefix capacity.");
            foreach (float v in newSamples)
                if (!float.IsFinite(v) || v < -1f || v > 1f)
                    throw new ArgumentException("PCM must be normalized finite samples.");
            if (newSamples.IsEmpty) return rows;
            int keep = samples < SampleRate ? 0 : Math.Min(rows, (samples - 280) / Hop + 1);
            newSamples.CopyTo(pcm.AsSpan(samples));
            samples += newSamples.Length;
            int nextRows = FrameCount(samples);
            session.RunRows(pcm.AsSpan(0, samples), features.AsSpan(0, nextRows * Bins), keep, nextRows);
            RowsComputed += nextRows - keep;
            rows = nextRows;
            return rows;
        }
    }

    internal sealed unsafe class Session
    {
        private readonly PeelFbank plan;
        private readonly global::Needle.RealFft? fft;
        private readonly PeelKissFft512.Session? exact;
        private readonly float[] time = new float[Fft];
        private readonly float[] real = new float[Fft / 2 + 1];
        private readonly float[] imag = new float[Fft / 2 + 1];

        internal Session(PeelFbank plan)
        {
            this.plan = plan ?? throw new ArgumentNullException(nameof(plan));
            if (plan.exactFft is null) fft = new(Fft);
            else exact = new(plan.exactFft);
        }

        internal int Run(ReadOnlySpan<float> pcm, Span<float> output)
        {
            int n = FrameCount(pcm.Length);
            if (output.Length != n * Bins || pcm.Overlaps(output))
                throw new ArgumentException("Invalid feature destination or aliased input.");
            foreach (float v in pcm)
                if (!float.IsFinite(v) || v < -1f || v > 1f)
                    throw new ArgumentException("PCM must be normalized finite samples.", nameof(pcm));
            RunRows(pcm, output, 0, n);
            return n;
        }

        internal void RunRows(ReadOnlySpan<float> pcm, Span<float> output, int firstFrame, int n)
        {
            if (firstFrame == n) return;

            time.AsSpan(FrameSize).Clear();
            fixed (float* td = time, re = real, im = imag)
            {
                for (int frame = firstFrame; frame < n; ++frame)
                {
                    int start = frame * Hop + Hop / 2 - FrameSize / 2;
                    if (start >= 0 && start <= pcm.Length - FrameSize)
                    {
                        pcm.Slice(start, FrameSize).CopyTo(time);
                    }
                    else
                    {
                        for (int i = 0; i < FrameSize; ++i)
                            time[i] = pcm[Reflect(start + i, pcm.Length)];
                    }
                    float sum = 0f;
                    for (int i = 0; i < FrameSize; ++i) sum += time[i];
                    float mean = sum / FrameSize;
                    for (int i = 0; i < FrameSize; ++i) time[i] -= mean;
                    for (int i = FrameSize - 1; i > 0; --i)
                        time[i] -= 0.97f * time[i - 1];
                    time[0] -= 0.97f * time[0];
                    for (int i = 0; i < FrameSize; ++i) time[i] *= plan.window[i];

                    if (exact is null) fft!.Forward(td, re, im);
                    else exact.Forward(time, real, imag);
                    for (int k = 0; k < Fft / 2; ++k)
                        real[k] = real[k] * real[k] + imag[k] * imag[k];
                    for (int b = 0; b < Bins; ++b)
                    {
                        float energy = 0f;
                        int w = plan.offset[b], end = plan.offset[b + 1], k = plan.first[b];
                        for (; w < end; ++w, ++k)
                            energy += plan.weights[w] * real[k];
                        output[frame * Bins + b] = MathF.Log(MathF.Max(energy, EnergyFloor));
                    }
                }
            }
        }

        private static int Reflect(int index, int length)
        {
            int period = 2 * length;
            int at = index % period;
            if (at < 0) at += period;
            return at < length ? at : period - 1 - at;
        }
    }
}
