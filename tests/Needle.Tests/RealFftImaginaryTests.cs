using System;
using Xunit;

namespace Needle.Tests;

public sealed unsafe class RealFftImaginaryTests
{
    [Theory]
    [InlineData(8)]
    [InlineData(16)]
    [InlineData(32)]
    [InlineData(64)]
    [InlineData(512)]
    [InlineData(1024)]
    public void ImaginaryOnlyMatchesFullForwardBits(int size)
    {
        var fft = new RealFft(size);
        var input = new float[size];
        var re = new float[size / 2 + 1];
        var im = new float[re.Length];
        var actual = new float[re.Length];
        var rng = new Random(1831 + size);
        for (int j = 0; j < 35; j++)
        {
            for (int i = 0; i < input.Length; i++)
                input[i] = j switch
                {
                    0 => 0f, 1 => -0f, 2 => i == 0 ? 1f : 0f,
                    3 => i == size - 1 ? -1f : 0f,
                    4 => (i & 1) == 0 ? 1f : -1f,
                    5 => (i & 1) == 0 ? float.Epsilon : -float.Epsilon,
                    6 => (i & 1) == 0 ? float.MaxValue / (16 * size) : -float.MaxValue / (16 * size),
                    7 => i % 3 == 0 ? -0f : i % 3 == 1 ? float.Epsilon : -float.Epsilon,
                    _ => (float)(rng.NextDouble() * 2 - 1) * 20f
                };
            Array.Fill(actual, -123.25f);
            fixed (float* a = input, r = re, m = im, p = actual)
            {
                fft.Forward(a, r, m);
                fft.ForwardImaginary(a, p);
            }
            for (int k = 0; k < actual.Length; k++)
                Assert.Equal(BitConverter.SingleToInt32Bits(im[k]), BitConverter.SingleToInt32Bits(actual[k]));
        }
    }
}
