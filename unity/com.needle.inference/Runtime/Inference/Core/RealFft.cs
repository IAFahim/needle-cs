#if NET10_0_OR_GREATER && !ENABLE_IL2CPP
#define NEEDLE_SIMD
#endif
using System;
#if NEEDLE_SIMD
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace Needle;

internal sealed unsafe class RealFft
{
    readonly int n;
    readonly int half;
    readonly int[] bitReverse;
    readonly float[] twiddleRe;
    readonly float[] twiddleIm;
    readonly float[] splitRe;
    readonly float[] splitIm;
    readonly float[] workRe;
    readonly float[] workIm;
    readonly float[] stageRe;
    readonly float[] stageIm;

    public int Size => n;

    public RealFft(int size)
    {
        if (size < 8 || (size & (size - 1)) != 0) throw new ArgumentException("FFT size must be a power of two of at least 8", nameof(size));
        n = size;
        half = size / 2;
        bitReverse = new int[half];
        var bits = 0;
        while ((1 << bits) < half) bits++;
        for (var i = 0; i < half; i++)
        {
            var r = 0;
            for (var b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
            bitReverse[i] = r;
        }
        twiddleRe = new float[half / 2];
        twiddleIm = new float[half / 2];
        for (var i = 0; i < half / 2; i++)
        {
            twiddleRe[i] = (float)Math.Cos(-2 * Math.PI * i / half);
            twiddleIm[i] = (float)Math.Sin(-2 * Math.PI * i / half);
        }
        splitRe = new float[half + 1];
        splitIm = new float[half + 1];
        for (var k = 0; k <= half; k++)
        {
            splitRe[k] = (float)Math.Cos(-2 * Math.PI * k / n);
            splitIm[k] = (float)Math.Sin(-2 * Math.PI * k / n);
        }
        workRe = new float[half];
        workIm = new float[half];
        stageRe = new float[half];
        stageIm = new float[half];
        for (var h = 1; h < half; h <<= 1)
        for (var k = 0; k < h; k++)
        {
            stageRe[h + k] = (float)Math.Cos(-Math.PI * k / h);
            stageIm[h + k] = (float)Math.Sin(-Math.PI * k / h);
        }
    }

    void Complex(float* re, float* im, bool inverse)
    {
        for (var i = 0; i < half; i++)
        {
            var j = bitReverse[i];
            if (j > i)
            {
                (re[i], re[j]) = (re[j], re[i]);
                (im[i], im[j]) = (im[j], im[i]);
            }
        }
        var sign = inverse ? -1f : 1f;
        for (var a = 0; a < half; a += 2)
        {
            var tr = re[a + 1];
            var ti = im[a + 1];
            re[a + 1] = re[a] - tr;
            im[a + 1] = im[a] - ti;
            re[a] += tr;
            im[a] += ti;
        }
        for (var start = 0; start < half; start += 4)
        {
            var a = start;
            var tr = re[a + 2];
            var ti = im[a + 2];
            re[a + 2] = re[a] - tr;
            im[a + 2] = im[a] - ti;
            re[a] += tr;
            im[a] += ti;
            a = start + 1;
            tr = sign * im[a + 2];
            ti = -sign * re[a + 2];
            re[a + 2] = re[a] - tr;
            im[a + 2] = im[a] - ti;
            re[a] += tr;
            im[a] += ti;
        }
        fixed (float* twr = stageRe, twi = stageIm)
        {
            for (var h = 4; h < half; h <<= 1)
            {
                var wr0 = twr + h;
                var wi0 = twi + h;
                for (var start = 0; start < half; start += 2 * h)
                {
                    var k = 0;
#if NEEDLE_SIMD
                    if (SpeechKernels.Path >= SpeechPath.Vector256 && h >= 8)
                    {
                        var vs = Vector256.Create(sign);
                        for (; k + 8 <= h; k += 8)
                        {
                            var wr = Avx.LoadVector256(wr0 + k);
                            var wi = Avx.LoadVector256(wi0 + k) * vs;
                            var ar = re + start + k;
                            var ai = im + start + k;
                            var br = Avx.LoadVector256(ar + h);
                            var bi = Avx.LoadVector256(ai + h);
                            var tr = br * wr - bi * wi;
                            var ti = br * wi + bi * wr;
                            var xr = Avx.LoadVector256(ar);
                            var xi = Avx.LoadVector256(ai);
                            Avx.Store(ar + h, xr - tr);
                            Avx.Store(ai + h, xi - ti);
                            Avx.Store(ar, xr + tr);
                            Avx.Store(ai, xi + ti);
                        }
                    }
                    if (SpeechKernels.Path == SpeechPath.Vector128)
                    {
                        var vs = Vector128.Create(sign);
                        for (; k + 4 <= h; k += 4)
                        {
                            var wr = Vector128.Load(wr0 + k);
                            var wi = Vector128.Load(wi0 + k) * vs;
                            var ar = re + start + k;
                            var ai = im + start + k;
                            var br = Vector128.Load(ar + h);
                            var bi = Vector128.Load(ai + h);
                            var tr = br * wr - bi * wi;
                            var ti = br * wi + bi * wr;
                            var xr = Vector128.Load(ar);
                            var xi = Vector128.Load(ai);
                            (xr - tr).Store(ar + h);
                            (xi - ti).Store(ai + h);
                            (xr + tr).Store(ar);
                            (xi + ti).Store(ai);
                        }
                    }
#endif
                    for (; k < h; k++)
                    {
                        var wr = wr0[k];
                        var wi = sign * wi0[k];
                        var a = start + k;
                        var b = a + h;
                        var tr = re[b] * wr - im[b] * wi;
                        var ti = re[b] * wi + im[b] * wr;
                        re[b] = re[a] - tr;
                        im[b] = im[a] - ti;
                        re[a] += tr;
                        im[a] += ti;
                    }
                }
            }
        }
    }

    public void Forward(float* input, float* outRe, float* outIm)
    {
        fixed (float* zr = workRe, zi = workIm, sr = splitRe, si = splitIm)
        {
            for (var i = 0; i < half; i++)
            {
                zr[i] = input[2 * i];
                zi[i] = input[2 * i + 1];
            }
            Complex(zr, zi, false);
            for (var k = 0; k <= half; k++)
            {
                var a = k == half ? 0 : k;
                var b = k == 0 ? 0 : half - k;
                var xr = zr[a];
                var xi = zi[a];
                var yr = zr[b];
                var yi = -zi[b];
                var er = 0.5f * (xr + yr);
                var ei = 0.5f * (xi + yi);
                var dr = 0.5f * (xr - yr);
                var di = 0.5f * (xi - yi);
                var or = di;
                var oi = -dr;
                outRe[k] = er + sr[k] * or - si[k] * oi;
                outIm[k] = ei + sr[k] * oi + si[k] * or;
            }
        }
    }

    // Phase-only real FFT for callers that consume the imaginary spectrum.
    // Keep the same deinterleave, complex FFT and imaginary split arithmetic
    // as Forward; do not compute or write the unused real spectrum.
    internal void ForwardImaginary(float* input, float* outIm)
    {
        fixed (float* zr = workRe, zi = workIm, sr = splitRe, si = splitIm)
        {
            for (var i = 0; i < half; i++)
            {
                zr[i] = input[2 * i];
                zi[i] = input[2 * i + 1];
            }
            Complex(zr, zi, false);
            for (var k = 0; k <= half; k++)
            {
                var a = k == half ? 0 : k;
                var b = k == 0 ? 0 : half - k;
                var xr = zr[a];
                var xi = zi[a];
                var yr = zr[b];
                var yi = -zi[b];
                var ei = 0.5f * (xi + yi);
                var dr = 0.5f * (xr - yr);
                var di = 0.5f * (xi - yi);
                var or = di;
                var oi = -dr;
                outIm[k] = ei + sr[k] * oi + si[k] * or;
            }
        }
    }

    public void Inverse(float* inRe, float* inIm, float* output)
    {
        fixed (float* zr = workRe, zi = workIm, sr = splitRe, si = splitIm)
        {
            for (var k = 0; k < half; k++)
            {
                var xr = inRe[k];
                var xi = k == 0 ? 0f : inIm[k];
                var yr = inRe[half - k];
                var yi = -(k == 0 ? 0f : inIm[half - k]);
                if (k == 0) yi = 0f;
                var er = xr + yr;
                var ei = xi + yi;
                var dr = xr - yr;
                var di = xi - yi;
                var wr = sr[k];
                var wi = -si[k];
                var or = dr * wr - di * wi;
                var oi = dr * wi + di * wr;
                zr[k] = er - oi;
                zi[k] = ei + or;
            }
            Complex(zr, zi, true);
            var scale = 1f / n;
            for (var i = 0; i < half; i++)
            {
                output[2 * i] = zr[i] * scale;
                output[2 * i + 1] = zi[i] * scale;
            }
        }
    }
}
