using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

namespace Needle;

internal readonly struct OnnxTensor
{
    public readonly int[] Dims;
    public readonly float[] Floats;
    public readonly long[] Longs;

    public OnnxTensor(int[] dims, float[] floats, long[] longs)
    {
        Dims = dims;
        Floats = floats;
        Longs = longs;
    }

    public int Count
    {
        get
        {
            var n = 1;
            foreach (var d in Dims) n *= d;
            return n;
        }
    }
}

internal static class OnnxTensors
{
    const int FloatType = 1;
    const int Int64Type = 7;

    public static Dictionary<string, OnnxTensor> ReadInitializers(string path) => ReadInitializers(File.ReadAllBytes(path));

    public static Dictionary<string, OnnxTensor> ReadInitializers(byte[] model)
    {
        var result = new Dictionary<string, OnnxTensor>(StringComparer.Ordinal);
        var at = 0;
        while (at < model.Length)
        {
            var (field, wire) = Key(model, ref at);
            if (field == 7 && wire == 2)
            {
                var length = (int)Varint(model, ref at);
                ReadGraph(model, at, at + length, result);
                at += length;
            }
            else Skip(model, ref at, wire);
        }
        if (result.Count == 0) throw new InvalidDataException("no initializers found; not an ONNX model");
        return result;
    }

    static void ReadGraph(byte[] b, int at, int end, Dictionary<string, OnnxTensor> result)
    {
        while (at < end)
        {
            var (field, wire) = Key(b, ref at);
            if (field == 5 && wire == 2)
            {
                var length = (int)Varint(b, ref at);
                var (name, tensor) = ReadTensor(b, at, at + length);
                if (name.Length > 0) result[name] = tensor;
                at += length;
            }
            else Skip(b, ref at, wire);
        }
    }

    static (string, OnnxTensor) ReadTensor(byte[] b, int at, int end)
    {
        var dims = new List<int>();
        var type = 0;
        var name = "";
        var floats = new List<float>();
        var longs = new List<long>();
        int rawAt = -1, rawLength = 0;
        while (at < end)
        {
            var (field, wire) = Key(b, ref at);
            switch (field)
            {
                case 1 when wire == 0: dims.Add(checked((int)Varint(b, ref at))); break;
                case 1 when wire == 2:
                {
                    var length = (int)Varint(b, ref at);
                    var stop = at + length;
                    while (at < stop) dims.Add(checked((int)Varint(b, ref at)));
                    break;
                }
                case 2 when wire == 0: type = (int)Varint(b, ref at); break;
                case 4 when wire == 2:
                {
                    var length = (int)Varint(b, ref at);
                    for (var i = 0; i < length; i += 4) floats.Add(BitConverter.ToSingle(b, at + i));
                    at += length;
                    break;
                }
                case 4 when wire == 5:
                    floats.Add(BitConverter.ToSingle(b, at));
                    at += 4;
                    break;
                case 7 when wire == 2:
                {
                    var length = (int)Varint(b, ref at);
                    var stop = at + length;
                    while (at < stop) longs.Add((long)Varint(b, ref at));
                    break;
                }
                case 7 when wire == 0: longs.Add((long)Varint(b, ref at)); break;
                case 8 when wire == 2:
                {
                    var length = (int)Varint(b, ref at);
                    name = Encoding.UTF8.GetString(b, at, length);
                    at += length;
                    break;
                }
                case 9 when wire == 2:
                    rawLength = (int)Varint(b, ref at);
                    rawAt = at;
                    at += rawLength;
                    break;
                case 14 when wire == 0:
                    if (Varint(b, ref at) != 0) throw new InvalidDataException("external ONNX tensor data is not supported");
                    break;
                default: Skip(b, ref at, wire); break;
            }
        }
        var count = 1;
        foreach (var d in dims) count *= d;
        float[] f = Array.Empty<float>();
        long[] l = Array.Empty<long>();
        if (type == FloatType)
        {
            if (rawAt >= 0)
            {
                if (rawLength != count * 4) throw new InvalidDataException($"tensor {name} raw size {rawLength} does not match its shape");
                f = new float[count];
                MemoryMarshal.Cast<byte, float>(new ReadOnlySpan<byte>(b, rawAt, rawLength)).CopyTo(f);
                if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("big-endian hosts are not supported");
            }
            else f = floats.ToArray();
        }
        else if (type == Int64Type)
        {
            if (rawAt >= 0)
            {
                l = new long[rawLength / 8];
                MemoryMarshal.Cast<byte, long>(new ReadOnlySpan<byte>(b, rawAt, rawLength)).CopyTo(l);
            }
            else l = longs.ToArray();
        }
        return (name, new OnnxTensor(dims.ToArray(), f, l));
    }

    static (int, int) Key(byte[] b, ref int at)
    {
        var key = Varint(b, ref at);
        return ((int)(key >> 3), (int)(key & 7));
    }

    static ulong Varint(byte[] b, ref int at)
    {
        ulong value = 0;
        var shift = 0;
        while (true)
        {
            if (at >= b.Length) throw new InvalidDataException("truncated ONNX protobuf");
            var c = b[at++];
            value |= (ulong)(c & 0x7f) << shift;
            if ((c & 0x80) == 0) return value;
            shift += 7;
            if (shift > 63) throw new InvalidDataException("bad varint in ONNX protobuf");
        }
    }

    static void Skip(byte[] b, ref int at, int wire)
    {
        switch (wire)
        {
            case 0: Varint(b, ref at); break;
            case 1: at += 8; break;
            case 2:
                var length = (int)Varint(b, ref at);
                at += length;
                break;
            case 5: at += 4; break;
            default: throw new InvalidDataException($"unsupported protobuf wire type {wire}");
        }
        if (at > b.Length) throw new InvalidDataException("truncated ONNX protobuf");
    }
}
