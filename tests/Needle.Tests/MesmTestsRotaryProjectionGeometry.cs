using System.IO;
using Xunit;

namespace Needle.Tests;

public sealed class MesmTestsRotaryProjectionGeometry
{
    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    [InlineData(6)]
    public void RotaryFeedForwardAcceptsMatchingProjectionLinks(int hidden)
    {
        using var model = MesmModel.Load(MesmTestsAttentionGeometry.BuildModel(2, raHiddenRows: hidden));
        Assert.True(model.HasRa);
        Assert.Equal(model.EncDim, model.EncRa.Pw1.Cols);
        Assert.Equal(hidden, model.EncRa.Pw1.Rows);
        Assert.Equal(hidden, model.EncRa.Pw2.Cols);
        Assert.Equal(model.EncDim, model.EncRa.Pw2.Rows);
    }

    [Fact]
    public void DisabledRotaryAttentionNeedsNoFeedForwardProjections()
    {
        using var model = MesmModel.Load(MesmTestsAttentionGeometry.BuildModel(0, hasRa: false,
            raFirstInputCols: 3, raHiddenRows: 6, raSecondInputCols: 7));
        Assert.False(model.HasRa);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(5)]
    public void RotaryFeedForwardRejectsFirstInputWidthDifferentFromEncoder(int cols)
    {
        Assert.Throws<InvalidDataException>(() =>
        {
            using var rejected = MesmModel.Load(MesmTestsAttentionGeometry.BuildModel(2,
                raFirstInputCols: cols, raHiddenRows: 6));
        });
    }

    [Theory]
    [InlineData(5)]
    [InlineData(7)]
    public void RotaryFeedForwardRejectsSecondInputWidthDifferentFromFirstOutput(int cols)
    {
        Assert.Throws<InvalidDataException>(() =>
        {
            using var rejected = MesmModel.Load(MesmTestsAttentionGeometry.BuildModel(2,
                raHiddenRows: 6, raSecondInputCols: cols));
        });
    }
}
