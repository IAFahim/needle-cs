using System.Collections.Generic;
using System.IO;
using System.Text;
using Xunit;

namespace Needle.Tests;

public sealed class MesmTestsPlx3Validation
{
    static byte[] BuildAbsoluteLexicon()
    {
        const int dim = 2, hidden = 3, blocks = 1, kernel = 3, entries = 2;
        const string chars = "acdtog", phons = "kd", alphabet = "kd";
        var q = new List<byte>();
        var half = new List<ushort>();
        void H(int count)
        {
            for (int i = 0; i < count; i++) half.Add(0x3c00);
        }
        void Q(int rows, int cols)
        {
            H(rows);
            q.AddRange(new byte[rows * cols]);
        }
        Q(chars.Length + 3, dim);
        Q(dim, 5);
        H(dim);
        Q(2 * dim, dim);
        H(2 * dim);
        for (int i = 0; i < blocks; i++)
        {
            Q(dim, kernel);
            H(dim);
            H(dim);
            H(dim);
            Q(hidden, dim);
            H(hidden);
            Q(dim, hidden);
            H(dim);
        }
        H(dim);
        H(dim);
        Q(phons.Length + 1, dim);
        H(phons.Length + 1);

        var cb = Encoding.UTF8.GetBytes(chars);
        var pb = Encoding.UTF8.GetBytes(phons);
        var ab = Encoding.UTF8.GetBytes(alphabet);
        var keys = Encoding.UTF8.GetBytes("cat\0dog\0");
        byte[] mids = { 1, 0, 2, 0 };
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream, Encoding.UTF8, true);
        writer.Write(Encoding.ASCII.GetBytes("PLX3"));
        writer.Write(1u | (3u << 8) | (2u << 16));
        foreach (var value in new[]
        {
            dim, hidden, blocks, kernel, chars.Length, phons.Length, entries,
            cb.Length, pb.Length, ab.Length, q.Count, half.Count * 2, keys.Length,
            0, mids.Length, 0, half.Count,
        }) writer.Write((uint)value);
        writer.Write(cb);
        writer.Write(pb);
        writer.Write(ab);
        writer.Write(q.ToArray());
        foreach (ushort v in half) writer.Write((byte)v);
        foreach (ushort v in half) writer.Write((byte)(v >> 8));
        writer.Write(new byte[] { 0, 0 });
        writer.Write(keys);
        writer.Write(new byte[] { 254, 254 });
        writer.Write(mids);
        writer.Flush();
        return stream.ToArray();
    }

    [Fact]
    public void AbsolutePronunciationAcceptsFirstAndLastDeclaredAlphabetSymbols()
    {
        var lexicon = Plx3Lexicon.Load(BuildAbsoluteLexicon());
        Assert.Equal("k", lexicon.LookupWord("cat"));
        Assert.Equal("d", lexicon.LookupWord("dog"));
    }

    [Theory]
    [InlineData(0, 3)]
    [InlineData(0, 255)]
    [InlineData(1, 3)]
    [InlineData(1, 255)]
    public void AbsolutePronunciationRejectsSymbolsBeyondTheAlphabetDuringLoad(int entry, int symbol)
    {
        var bytes = BuildAbsoluteLexicon();
        int at = bytes.Length - 4 + 2 * entry;
        Assert.Equal((byte)(entry + 1), bytes[at]);
        bytes[at] = (byte)symbol;
        Assert.Throws<InvalidDataException>(() => Plx3Lexicon.Load(bytes));
    }

    [Fact]
    public void AbsolutePronunciationRejectsATruncatedTerminatorDuringLoad()
    {
        var bytes = BuildAbsoluteLexicon();
        bytes[bytes.Length - 1] = 1;
        Assert.Throws<InvalidDataException>(() => Plx3Lexicon.Load(bytes));
    }
}
