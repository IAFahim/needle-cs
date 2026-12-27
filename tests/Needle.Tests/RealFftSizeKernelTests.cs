using System;
using Xunit;

namespace Needle.Tests;

public sealed class RealFftSizeKernelTests
{
    [Theory]
    [InlineData(-1)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(6)]
    [InlineData(7)]
    [InlineData(9)]
    [InlineData(12)]
    public void ConstructorRejectsUnsupportedSizes(int size)
    {
        Assert.Throws<ArgumentException>(() => { _ = new RealFft(size); });
    }

    [Theory]
    [InlineData(8)]
    [InlineData(16)]
    [InlineData(512)]
    [InlineData(1024)]
    public void ConstructorAcceptsSupportedSizes(int size)
    {
        Assert.Equal(size, new RealFft(size).Size);
    }
}
