using System.IO;
using Xunit;

namespace Needle.Tests;

public sealed class MesmTestsAcousticGeometry
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FirstAcousticProjectionAcceptsTheEncoderWidth(bool hasRa)
    {
        using var model = MesmModel.Load(MesmTestsAttentionGeometry.BuildModel(2, hasRa, acousticInputCols: 4));
        Assert.Equal(4, model.EncDim);
        Assert.Equal(hasRa, model.HasRa);
    }

    [Theory]
    [InlineData(0, true)]
    [InlineData(0, false)]
    [InlineData(3, true)]
    [InlineData(3, false)]
    [InlineData(5, true)]
    [InlineData(5, false)]
    [InlineData(65, true)]
    [InlineData(65, false)]
    public void FirstAcousticProjectionRejectsWrongInputWidthDuringModelLoad(int cols, bool hasRa)
    {
        Assert.Throws<InvalidDataException>(() =>
        {
            using var rejected = MesmModel.Load(MesmTestsAttentionGeometry.BuildModel(2, hasRa, acousticInputCols: cols));
        });
    }
}
