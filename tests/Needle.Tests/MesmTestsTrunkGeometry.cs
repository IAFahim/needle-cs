using System.IO;
using Xunit;

namespace Needle.Tests;

public sealed class MesmTestsTrunkGeometry
{
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void TrunkAcceptsMatchingChannelLinks(bool hasRa, bool variedTrunkChannels)
    {
        using var model = MesmModel.Load(MesmTestsAttentionGeometry.BuildModel(1, hasRa, variedTrunkChannels: variedTrunkChannels));
        int expectedInput = model.AcousticL2.Rows + 2;
        Assert.Equal(3, model.TrunkBlocks.Length);
        for (int b = 0; b < model.TrunkBlocks.Length; b++)
        {
            var block = model.TrunkBlocks[b];
            Assert.Equal(expectedInput, block.InCh);
            Assert.Equal(block.OutCh, block.Sc.Rows);
            Assert.Equal(b == 2 || !variedTrunkChannels ? 4 : b == 0 ? 3 : 5, block.OutCh);
            expectedInput = block.OutCh + model.TrAres.Rows + 2;
        }
        Assert.Equal(model.TrOutDim, model.TrunkBlocks[2].OutCh);
        Assert.Equal(model.TrOutDim * model.HInpK, model.HeadInp.Cols);
    }

    [Theory]
    [InlineData(0, -1)]
    [InlineData(0, 1)]
    [InlineData(1, -1)]
    [InlineData(1, 1)]
    [InlineData(2, -1)]
    [InlineData(2, 1)]
    public void TrunkRejectsInputWidthDifferentFromItsConcatenatedProducer(int block, int delta)
    {
        Assert.Throws<InvalidDataException>(() =>
        {
            using var rejected = MesmModel.Load(MesmTestsAttentionGeometry.BuildModel(1, false,
                variedTrunkChannels: true, trunkBlock: block, trunkInputDelta: delta));
        });
    }

    [Theory]
    [InlineData(0, -1)]
    [InlineData(0, 1)]
    [InlineData(1, -1)]
    [InlineData(1, 1)]
    [InlineData(2, -1)]
    [InlineData(2, 1)]
    public void TrunkRejectsShortcutOutputWidthUnequalToConvolutionOutput(int block, int delta)
    {
        Assert.Throws<InvalidDataException>(() =>
        {
            using var rejected = MesmModel.Load(MesmTestsAttentionGeometry.BuildModel(1, false,
                variedTrunkChannels: true, trunkBlock: block, trunkShortcutDelta: delta));
        });
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(1)]
    public void TrunkRejectsLastOutputWidthDifferentFromHeadInputConfiguration(int delta)
    {
        Assert.Throws<InvalidDataException>(() =>
        {
            using var rejected = MesmModel.Load(MesmTestsAttentionGeometry.BuildModel(1, false,
                variedTrunkChannels: true, finalTrunkOutputDelta: delta));
        });
    }
}
