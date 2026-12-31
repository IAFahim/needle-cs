using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Threading;

namespace Needle.Experimental.Peel
{
    internal enum PeelPinnedGraph : byte { Encoder, Decoder, Joiner }

    internal enum PeelTensorType : byte { Float = 1, Int8 = 3, Int64 = 7 }

    internal sealed class PeelTensor
    {
        private readonly byte[] data;
        private readonly int start, size;
        private readonly int[] dims;

        internal PeelTensor(PeelTensorType type, int[] dims, byte[] data, int start, int size)
        {
            Type = type;
            this.dims = dims;
            this.data = data;
            this.start = start;
            this.size = size;
        }

        internal PeelTensorType Type { get; }
        internal ReadOnlySpan<int> Dims => dims;
        internal ReadOnlySpan<byte> Bytes => data.AsSpan(start, size);

        internal float[] CopyFloats()
        {
            if (Type != PeelTensorType.Float) throw new InvalidDataException("Expected float tensor.");
            float[] result = new float[size / 4];
            for (int i = 0; i < result.Length; ++i)
                result[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(Bytes.Slice(i * 4, 4)));
            return result;
        }

        internal sbyte[] CopyTransposedInt8()
        {
            if (Type != PeelTensorType.Int8 || dims.Length != 2)
                throw new InvalidDataException("Expected rank-two int8 tensor.");
            sbyte[] result = new sbyte[size];
            int rows = dims[0], columns = dims[1];
            ReadOnlySpan<byte> values = Bytes;
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < columns; ++c)
                    result[c * rows + r] = unchecked((sbyte)values[r * columns + c]);
            return result;
        }
    }

    internal sealed class PeelPinnedModelTensors
    {
        internal const int MaxBytes = 80_000_000;
        private const int ReadChunkBytes = 65536;
        private const int MaxTensors = 4096, MaxRank = 8, MaxNameBytes = 1024, MaxTypedChunks = 4096;
        private static readonly UTF8Encoding StrictUtf8 = new UTF8Encoding(false, true);
        private readonly Dictionary<string, PeelTensor> tensors;

        private PeelPinnedModelTensors(Dictionary<string, PeelTensor> tensors) => this.tensors = tensors;

        internal int Count => tensors.Count;
        internal IEnumerable<string> Names
        {
            get
            {
                foreach (string name in tensors.Keys) yield return name;
            }
        }

        internal PeelTensor Require(string name)
        {
            if (!tensors.TryGetValue(name, out PeelTensor? tensor))
                throw new InvalidDataException("Missing initializer: " + name);
            return tensor;
        }

        internal PeelTensor Require(string name, PeelTensorType type, params int[] shape)
        {
            PeelTensor tensor = Require(name);
            if (tensor.Type != type || !tensor.Dims.SequenceEqual(shape))
                throw new InvalidDataException("Unexpected initializer dtype or shape: " + name);
            return tensor;
        }

        internal void RequireZero(string name, int width)
        {
            foreach (byte value in Require(name, PeelTensorType.Int8, width).Bytes)
                if (value != 0) throw new InvalidDataException("Unexpected nonzero zero-point: " + name);
        }

        internal static PeelPinnedModelTensors Open(PeelPinnedGraph graph, string directory, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            string file, sha;
            int size, count;
            switch (graph)
            {
                case PeelPinnedGraph.Encoder:
                    file = "encoder.int8.onnx";
                    sha = "1d4aebf88769c32a29b0c57a27b66cb6e857b2816a42543f44715a92bb903299";
                    size = 69_150_050; count = 1382; break;
                case PeelPinnedGraph.Decoder:
                    file = "decoder.int8.onnx";
                    sha = "f563130651337cc46c051b1610feca10c546efe0831d4a9e4add25b896543baa";
                    size = 1_317_934; count = 9; break;
                case PeelPinnedGraph.Joiner:
                    file = "joiner.int8.onnx";
                    sha = "7aa80a0f34fc9892ced0786ca352e479462386dba265788535a198fa718b2cb7";
                    size = 261_395; count = 4; break;
                default: throw new ArgumentOutOfRangeException(nameof(graph));
            }
            if (string.IsNullOrEmpty(directory)) throw new ArgumentException("A local model directory is required.", nameof(directory));
            using var stream = new FileStream(Path.Combine(directory, file), FileMode.Open, FileAccess.Read, FileShare.Read);
            var model = ReadVerifiedStream(stream, size, sha, cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            if (model.Count != count) throw Bad("unexpected pinned initializer count");
            return model;
        }

        internal static PeelPinnedModelTensors ReadVerifiedStream(Stream stream, int size, string sha, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (size <= 0 || size > MaxBytes || stream.Length != size) throw Bad("unexpected pinned model length");
            cancellationToken.ThrowIfCancellationRequested();
            byte[] owned = new byte[size];
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            int offset = 0;
            while (offset < size)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int n = stream.Read(owned, offset, Math.Min(ReadChunkBytes, size - offset));
                cancellationToken.ThrowIfCancellationRequested();
                if (n == 0) throw Bad("truncated pinned model");
                hash.AppendData(owned, offset, n);
                offset += n;
            }
            cancellationToken.ThrowIfCancellationRequested();
            int trailing = stream.ReadByte();
            cancellationToken.ThrowIfCancellationRequested();
            if (trailing != -1) throw Bad("unexpected pinned model length");
            byte[] digest = hash.GetHashAndReset();
            cancellationToken.ThrowIfCancellationRequested();
            CheckHash(digest, sha);
            cancellationToken.ThrowIfCancellationRequested();
            return ParseOwned(owned, cancellationToken);
        }

        internal static PeelPinnedModelTensors ReadVerified(ReadOnlySpan<byte> bytes, int size, string sha)
        {
            if (size <= 0 || size > MaxBytes || bytes.Length != size) throw Bad("unexpected model length");
            return AuthenticateAndParse(bytes.ToArray(), sha);
        }

        private static PeelPinnedModelTensors AuthenticateAndParse(byte[] bytes, string sha)
        {
            using var hash = SHA256.Create();
            CheckHash(hash.ComputeHash(bytes), sha);
            return ParseOwned(bytes, default);
        }

        private static void CheckHash(byte[] digest, string sha)
        {
            string actual = BitConverter.ToString(digest).Replace("-", "");
            if (!actual.Equals(sha, StringComparison.OrdinalIgnoreCase))
                throw Bad("model SHA-256 mismatch");
        }

        private static InvalidDataException Bad(string reason) => new InvalidDataException("Invalid pinned Peel ONNX: " + reason);

        private readonly struct Field
        {
            internal readonly int Number, Wire, Start, Size;
            internal readonly ulong Value;
            internal Field(int number, int wire, int start, int size, ulong value)
            {
                Number = number; Wire = wire; Start = start; Size = size; Value = value;
            }
        }

        private ref struct Reader
        {
            private readonly byte[] bytes;
            private readonly int end;
            private int at;

            internal Reader(byte[] bytes, int start, int size)
            {
                if (start < 0 || size < 0 || start > bytes.Length || size > bytes.Length - start)
                    throw Bad("invalid message boundary");
                this.bytes = bytes;
                at = start;
                end = start + size;
            }

            internal bool More => at < end;

            internal ulong Varint()
            {
                ulong value = 0;
                for (int i = 0; i < 10; ++i)
                {
                    if (at == end) throw Bad("truncated varint");
                    byte b = bytes[at++];
                    if (i == 9 && b > 1) throw Bad("varint overflow");
                    value |= (ulong)(b & 127) << (7 * i);
                    if ((b & 128) == 0)
                    {
                        if (i != 0 && b == 0) throw Bad("noncanonical varint");
                        return value;
                    }
                }
                throw Bad("varint overflow");
            }

            internal Field Next()
            {
                ulong key = Varint();
                ulong number = key >> 3;
                int wire = (int)(key & 7);
                if (number == 0 || number > 536_870_911) throw Bad("invalid field number");
                if (wire == 0) return new Field((int)number, wire, 0, 0, Varint());
                ulong n;
                switch (wire)
                {
                    case 1: n = 8; break;
                    case 2: n = Varint(); break;
                    case 5: n = 4; break;
                    default: throw Bad("unsupported wire type");
                }
                if (n > (ulong)(end - at)) throw Bad("field crosses message boundary");
                int start = at;
                at += (int)n;
                return new Field((int)number, wire, start, (int)n, 0);
            }
        }

        private static void Wire(Field field, int wire)
        {
            if (field.Wire != wire) throw Bad("unexpected wire type");
        }

        private static PeelPinnedModelTensors ParseOwned(byte[] bytes, CancellationToken cancellationToken)
        {
            var model = new Reader(bytes, 0, bytes.Length);
            var tensors = new Dictionary<string, PeelTensor>(StringComparer.Ordinal);
            bool graph = false;
            while (model.More)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Field field = model.Next();
                if (field.Number != 7) continue;
                Wire(field, 2);
                if (graph) throw Bad("duplicate model graph");
                graph = true;
                var reader = new Reader(bytes, field.Start, field.Size);
                while (reader.More)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    Field f = reader.Next();
                    if (f.Number == 15) throw Bad("sparse initializers are not supported");
                    if (f.Number != 5) continue;
                    Wire(f, 2);
                    if (tensors.Count == MaxTensors) throw Bad("too many initializers");
                    var pair = ReadTensor(bytes, f, cancellationToken);
                    if (tensors.ContainsKey(pair.Key)) throw Bad("duplicate initializer name");
                    tensors.Add(pair.Key, pair.Value);
                }
            }
            cancellationToken.ThrowIfCancellationRequested();
            if (!graph || tensors.Count == 0) throw Bad("missing graph initializers");
            return new PeelPinnedModelTensors(tensors);
        }

        private static void AppendDim(List<int> dims, ulong value)
        {
            if (value > int.MaxValue || dims.Count == MaxRank) throw Bad("invalid dimension");
            dims.Add((int)value);
        }

        private static KeyValuePair<string, PeelTensor> ReadTensor(byte[] bytes, Field outer, CancellationToken cancellationToken)
        {
            var reader = new Reader(bytes, outer.Start, outer.Size);
            var dims = new List<int>();
            var typed = new List<Field>();
            string? name = null;
            int type = 0, typedType = 0;
            Field? raw = null;
            bool located = false, hasType = false;
            while (reader.More)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Field f = reader.Next();
                switch (f.Number)
                {
                    case 1:
                        if (f.Wire == 0) AppendDim(dims, f.Value);
                        else
                        {
                            Wire(f, 2);
                            var packed = new Reader(bytes, f.Start, f.Size);
                            while (packed.More) AppendDim(dims, packed.Varint());
                        }
                        break;
                    case 2:
                        Wire(f, 0);
                        if (hasType || f.Value > int.MaxValue) throw Bad("duplicate or invalid data type");
                        hasType = true; type = (int)f.Value;
                        break;
                    case 3: throw Bad("segmented tensor is not supported");
                    case 4:
                    case 5:
                    case 7:
                        int t = f.Number == 4 ? 1 : f.Number == 5 ? 3 : 7;
                        if (typedType != 0 && typedType != t) throw Bad("mixed typed tensor storage");
                        typedType = t;
                        if (f.Wire != 2 && f.Wire != (t == 1 ? 5 : 0)) throw Bad("invalid typed tensor storage");
                        if (typed.Count == MaxTypedChunks) throw Bad("too many typed chunks");
                        typed.Add(f);
                        break;
                    case 6:
                    case 10:
                    case 11: throw Bad("unsupported typed tensor storage");
                    case 8:
                        Wire(f, 2);
                        if (name != null || f.Size == 0 || f.Size > MaxNameBytes) throw Bad("duplicate or invalid name");
                        try { name = StrictUtf8.GetString(bytes, f.Start, f.Size); }
                        catch (DecoderFallbackException) { throw Bad("invalid UTF-8 name"); }
                        if (name.IndexOf('\0') >= 0) throw Bad("invalid name");
                        break;
                    case 9:
                        Wire(f, 2);
                        if (raw.HasValue) throw Bad("duplicate raw storage");
                        raw = f;
                        break;
                    case 13: throw Bad("external tensor data is not supported");
                    case 14:
                        Wire(f, 0);
                        if (located || f.Value != 0) throw Bad("duplicate or external tensor location");
                        located = true;
                        break;
                }
            }
            if (name == null || !hasType) throw Bad("missing tensor name or type");
            int width = type == 1 ? 4 : type == 3 ? 1 : type == 7 ? 8 : throw Bad("unsupported tensor data type");
            int count = 1;
            foreach (int d in dims)
            {
                if (d != 0 && count > MaxBytes / width / d) throw Bad("tensor shape exceeds size bound");
                count *= d;
            }
            int size = count * width;
            PeelTensor tensor;
            if (raw.HasValue)
            {
                Field f = raw.Value;
                if (typed.Count != 0 || f.Size != size) throw Bad("mixed storage or raw tensor size mismatch");
                tensor = new PeelTensor((PeelTensorType)type, dims.ToArray(), bytes, f.Start, size);
            }
            else
            {
                if (typedType != type && (typedType != 0 || count != 0)) throw Bad("missing or mismatched typed data");
                byte[] materialized = ReadTyped(bytes, typed, type, size, cancellationToken);
                tensor = new PeelTensor((PeelTensorType)type, dims.ToArray(), materialized, 0, size);
            }
            cancellationToken.ThrowIfCancellationRequested();
            return new KeyValuePair<string, PeelTensor>(name, tensor);
        }

        private static byte[] ReadTyped(byte[] bytes, List<Field> chunks, int type, int size, CancellationToken cancellationToken)
        {
            int actual = 0;
            foreach (Field f in chunks)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (type == 1)
                {
                    if ((f.Size & 3) != 0 || f.Size > size - actual) throw Bad("typed float count mismatch");
                    actual += f.Size;
                }
                else if (f.Wire == 0)
                {
                    if (type == 3) Int8(f.Value);
                    int width = type == 3 ? 1 : 8;
                    if (width > size - actual) throw Bad("typed integer count mismatch");
                    actual += width;
                }
                else
                {
                    var packed = new Reader(bytes, f.Start, f.Size);
                    int width = type == 3 ? 1 : 8;
                    while (packed.More)
                    {
                        if ((actual & 4095) == 0) cancellationToken.ThrowIfCancellationRequested();
                        ulong v = packed.Varint();
                        if (type == 3) Int8(v);
                        if (width > size - actual) throw Bad("typed integer count mismatch");
                        actual += width;
                    }
                }
            }
            if (actual != size) throw Bad("typed tensor count mismatch");
            cancellationToken.ThrowIfCancellationRequested();
            var result = new byte[size];
            int at = 0;
            foreach (Field f in chunks)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (type == 1)
                {
                    for (int copied = 0; copied < f.Size;)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        int n = Math.Min(ReadChunkBytes, f.Size - copied);
                        Buffer.BlockCopy(bytes, f.Start + copied, result, at, n);
                        at += n;
                        copied += n;
                    }
                }
                else if (f.Wire == 0) WriteInt(result, ref at, type, f.Value);
                else
                {
                    var packed = new Reader(bytes, f.Start, f.Size);
                    while (packed.More)
                    {
                        if ((at & 4095) == 0) cancellationToken.ThrowIfCancellationRequested();
                        WriteInt(result, ref at, type, packed.Varint());
                    }
                }
            }
            cancellationToken.ThrowIfCancellationRequested();
            return result;
        }

        private static byte Int8(ulong value)
        {
            if (value <= 127 || value >= 0xffffffffffffff80UL) return unchecked((byte)value);
            throw Bad("int8 value out of range");
        }

        private static void WriteInt(byte[] result, ref int at, int type, ulong value)
        {
            if (type == 3) result[at++] = Int8(value);
            else
            {
                BinaryPrimitives.WriteUInt64LittleEndian(result.AsSpan(at, 8), value);
                at += 8;
            }
        }
    }
}
