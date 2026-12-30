using System.Collections.Generic;
using System.IO;
using System.Text;
using Xunit;

namespace Needle.Tests;

public sealed class MesmTestsAttentionGeometry
{
    internal static byte[] BuildModel(int heads, bool hasRa = true, int? acousticInputCols = null, bool variedTrunkChannels = false,
        int trunkBlock = -1, int trunkInputDelta = 0, int trunkShortcutDelta = 0, int finalTrunkOutputDelta = 0,
        int? raFirstInputCols = null, int? raHiddenRows = null, int? raSecondInputCols = null,
        ushort embeddingValue = 0, bool duplicateEmbedding = false, bool duplicateFirst = false)
    {
        const int dim = 4, hidden = 4, kernel = 3, aDim = 4, aresDim = 2, trOut = 4, vocab = 178;
        var tensors = new List<(string Name, ushort Rows, ushort Cols, ushort Value)>();
        void Add(string name, int rows, int cols, ushort value = 0)
        {
            tensors.Add((name, checked((ushort)rows), checked((ushort)cols), value));
        }
        void Ln(string name, int width)
        {
            Add(name + ".g", 1, width, 0x3c00);
            Add(name + ".b", 1, width);
        }
        void Linear(string name, int rows, int cols, bool bias = true)
        {
            Add(name + ".w", rows, cols);
            if (bias) Add(name + ".b", 1, rows);
        }
        void Block(string name)
        {
            Add(name + ".dw.w", dim, kernel);
            Add(name + ".dw.b", 1, dim);
            Ln(name + ".ln", dim);
            Linear(name + ".pw1", hidden, dim);
            Linear(name + ".pw2", dim, hidden);
        }
        if (duplicateEmbedding && duplicateFirst) Add("e.emb", vocab, dim, 0x3c00);
        Add("e.emb", vocab, dim, embeddingValue);
        if (duplicateEmbedding && !duplicateFirst) Add("e.emb", vocab, dim, 0x3c00);
        Ln("e.ln0", dim);
        Block("e.b0");
        if (hasRa)
        {
            Ln("e.ra.ln1", dim);
            Linear("e.ra.qkv", 3 * dim, dim);
            Linear("e.ra.o", dim, dim);
            Ln("e.ra.ln2", dim);
            int raHidden = raHiddenRows ?? hidden;
            Linear("e.ra.pw1", raHidden, raFirstInputCols ?? dim);
            Linear("e.ra.pw2", dim, raSecondInputCols ?? raHidden);
        }
        Ln("e.norm", dim);
        Block("u");
        Linear("u.proj", 2, dim);
        Linear("a.l1", aDim, acousticInputCols ?? dim);
        Linear("a.l2", aDim, aDim);
        Linear("f.in", dim, 2 * dim + 3);
        Block("f.b0");
        Block("f.fn");
        Block("f.fn1");
        Ln("f.fn.n", dim);
        Linear("f.fn.p", 4, dim);
        Linear("tr.f0", 1, 3);
        Linear("tr.n", 1, 3);
        Linear("tr.ares", aresDim, aDim);
        int previousOut = 0;
        for (int b = 0; b < 3; b++)
        {
            string name = "tr.b" + b;
            int input = b == 0 ? aDim + 2 : previousOut + aresDim + 2;
            if (b == trunkBlock) input += trunkInputDelta;
            int output = b == 2 ? trOut + finalTrunkOutputDelta :
                variedTrunkChannels ? b == 0 ? trOut - 1 : trOut + 1 : trOut;
            int shortcutRows = output + (b == trunkBlock ? trunkShortcutDelta : 0);
            Linear(name + ".sc", shortcutRows, input, false);
            Add(name + ".n1.a", 1, input, 0x3c00);
            Add(name + ".n1.b", 1, input);
            Linear(name + ".c1", output, input * 3);
            Linear(name + ".c2", output, output * 3);
            previousOut = output;
            if (b == 2)
            {
                Add(name + ".pw", input, 3);
                Add(name + ".pb", 1, input);
            }
        }
        Linear("h.inp", dim, trOut * kernel);
        Ln("h.n0", dim);
        Block("h.b0");
        Ln("h.n1", dim);
        Linear("h.out", 2 * MesmModel.OutChannels, dim);

        short[] config =
        {
            dim, hidden, 1, kernel, 0, (short)(hasRa ? 1 : 0), checked((short)heads),
            hidden, kernel, 2,
            dim, hidden, 1, kernel, hidden,
            dim, hidden, 1, 2, 80, trOut, 0, kernel, kernel, vocab,
        };
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream, Encoding.UTF8, true);
        writer.Write(Encoding.ASCII.GetBytes("PDN5"));
        writer.Write((ushort)5);
        writer.Write((ushort)0);
        writer.Write((ushort)config.Length);
        writer.Write((ushort)2);
        writer.Write(checked((ushort)tensors.Count));
        writer.Write((ushort)0);
        foreach (short value in config) writer.Write(value);
        writer.Write(200f);
        writer.Write(1e-5f);
        foreach (var t in tensors)
        {
            var name = Encoding.UTF8.GetBytes(t.Name);
            writer.Write(checked((byte)name.Length));
            writer.Write(name);
            writer.Write((byte)1);
            writer.Write(t.Rows);
            writer.Write(t.Cols);
            writer.Write((ushort)0);
        }
        foreach (var t in tensors)
            for (int i = 0; i < t.Rows * t.Cols; i++)
                writer.Write(t.Value);
        writer.Flush();
        return stream.ToArray();
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void RotaryAttentionAcceptsPositiveHeadCountsThatPartitionTheEncoder(int heads)
    {
        using var model = MesmModel.Load(BuildModel(heads));
        Assert.True(model.HasRa);
        Assert.Equal(4, model.EncDim);
        Assert.Equal(heads, model.RaHeads);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(0)]
    [InlineData(3)]
    [InlineData(5)]
    public void RotaryAttentionRejectsInvalidHeadCountsDuringModelLoad(int heads)
    {
        Assert.Throws<InvalidDataException>(() =>
        {
            using var rejected = MesmModel.Load(BuildModel(heads));
        });
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    public void DisabledRotaryAttentionDoesNotRequireAHeadPartition(int heads)
    {
        using var model = MesmModel.Load(BuildModel(heads, hasRa: false));
        Assert.False(model.HasRa);
        Assert.Equal(4, model.EncDim);
        Assert.Equal(heads, model.RaHeads);
    }
}
