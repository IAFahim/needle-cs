using System;
using System.IO;
using Xunit;

namespace Needle.Tests;

public sealed class MesmTestsTensorNames
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public unsafe void UniqueEmbeddingTensorLoadsItsOwnFiniteValue(bool nonzero)
    {
        ushort value = nonzero ? (ushort)0x3c00 : (ushort)0;
        using var model = MesmModel.Load(MesmTestsAttentionGeometry.BuildModel(2, embeddingValue: value));
        Assert.Equal(4, model.EncDim);
        Assert.Equal(178, model.Vocab);
        Assert.Equal(nonzero ? 1f : 0f, model.Emb[0]);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public unsafe void DuplicateEmbeddingTensorNamesAreRejectedRegardlessOfOrder(bool duplicateFirst)
    {
        Assert.Throws<InvalidDataException>(() =>
        {
            using var accepted = MesmModel.Load(MesmTestsAttentionGeometry.BuildModel(2,
                hasRa: false, duplicateEmbedding: true, duplicateFirst: duplicateFirst));
            Assert.Equal(4, accepted.EncDim);
            Assert.Equal(178, accepted.Vocab);
            float selected = accepted.Emb[0];
            Assert.Equal(duplicateFirst ? 0f : 1f, selected);
            Console.WriteLine($"Duplicate e.emb accepted: duplicateFirst={duplicateFirst}, selected finite value={selected}");
        });
    }
}
