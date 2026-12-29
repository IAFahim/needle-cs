using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace Needle;

public sealed unsafe class Tokenizer : IDisposable
{
    const byte UserDefined = 3;
    const byte ByteType = 4;
    const byte ControlType = 2;
    const byte UnknownType = 1;
    const int HeaderBytes = 24;
    const int RecordBytes = 7;

    struct Merge
    {
        public float Score;
        public int Left, RightEnd;
    }

    readonly int pieceCount;
    readonly bool addDummyPrefix;
    readonly bool byteFallback;
    readonly int unknownId;
    readonly int maxInput;
    public int EndId { get; }
    public int BeginId { get; }
    public int PadId { get; }

    readonly byte* blob;
    readonly int* pieceOffset;
    readonly ushort* pieceLength;
    readonly float* pieceScore;
    readonly byte* pieceType;
    readonly int* table;
    readonly int* shortIds;
    readonly uint tableMask;
    readonly int* byteIds;
    readonly int* markers;
    readonly int markerCount;
    readonly int maxMergeLength;

    Arena arena;
    readonly byte* escaped;
    readonly int* symbolEnd, previousSymbol;
    readonly Merge* heap;

    internal byte* SharedBlob => blob;
    internal int SharedPieceCount => pieceCount;
    internal bool SharedAddDummyPrefix => addDummyPrefix;
    internal bool SharedByteFallback => byteFallback;
    internal int SharedUnknownId => unknownId;
    internal int* SharedPieceOffset => pieceOffset;
    internal ushort* SharedPieceLength => pieceLength;
    internal float* SharedPieceScore => pieceScore;
    internal byte* SharedPieceType => pieceType;
    internal int* SharedTable => table;
    internal uint SharedTableMask => tableMask;
    internal int* SharedByteIds => byteIds;
    internal int* SharedMarkers => markers;
    internal int SharedMarkerCount => markerCount;

    internal Tokenizer(Vocabulary vocabulary, int maxInputBytes)
    {
        var shared = vocabulary.Tables;
        maxInput = maxInputBytes;
        blob = shared.SharedBlob;
        pieceCount = shared.SharedPieceCount;
        PadId = shared.PadId;
        EndId = shared.EndId;
        BeginId = shared.BeginId;
        unknownId = shared.SharedUnknownId;
        addDummyPrefix = shared.SharedAddDummyPrefix;
        byteFallback = shared.SharedByteFallback;
        pieceOffset = shared.SharedPieceOffset;
        pieceLength = shared.SharedPieceLength;
        pieceScore = shared.SharedPieceScore;
        pieceType = shared.SharedPieceType;
        table = shared.SharedTable;
        shortIds = shared.shortIds;
        tableMask = shared.SharedTableMask;
        byteIds = shared.SharedByteIds;
        markers = shared.SharedMarkers;
        markerCount = shared.SharedMarkerCount;
        maxMergeLength = shared.maxMergeLength;

        var worst = EscapedCapacity(maxInput);
        arena = new Arena(checked(ScratchBytes(worst, maxInput) + 3 * 63));
        TakeScratch(worst, maxInput, out escaped, out symbolEnd, out previousSymbol, out heap);
    }

    public Tokenizer(Model model, int maxInputBytes = 1 << 16)
    {
        maxInput = maxInputBytes;
        blob = model.TokenizerBlob;
        var length = model.TokenizerLength;
        if (length < HeaderBytes) throw Corrupt($"the blob has {length} bytes, shorter than its {HeaderBytes}-byte header");
        var header = (uint*)blob;
        if (header[0] > (length - HeaderBytes) / RecordBytes) throw Corrupt($"the header declares {header[0]} pieces, more than its {length} bytes can hold");
        var end = blob + length;
        var walk = blob + HeaderBytes;
        var markersFound = 0;
        var hashedCount = 0;
        Span<byte> twoByteRows = stackalloc byte[256];
        twoByteRows.Clear();
        var rows = 0;
        for (var id = 0; id < header[0]; id++)
        {
            if (end - walk < RecordBytes || end - walk - RecordBytes < *(ushort*)(walk + 5)) throw Corrupt($"piece {id} runs past the end of the {length}-byte blob");
            if (walk[4] == ByteType && (*(ushort*)(walk + 5) < 5 || !IsHex(walk[RecordBytes + 3]) || !IsHex(walk[RecordBytes + 4]))) throw Corrupt($"piece {id} is a byte piece but does not spell <0xHH>");
            if (walk[4] == UserDefined) markersFound++;
            var n = *(ushort*)(walk + 5);
            if (n == 2)
            {
                var first = walk[RecordBytes];
                if (twoByteRows[first] == 0) { twoByteRows[first] = 1; rows++; }
            }
            else if (n != 1) hashedCount++;
            walk += RecordBytes + *(ushort*)(walk + 5);
        }
        pieceCount = (int)header[0];
        PadId = (int)header[1];
        EndId = (int)header[2];
        BeginId = (int)header[3];
        unknownId = (int)header[4];
        addDummyPrefix = blob[20] != 0;
        byteFallback = blob[21] != 0;

        var worst = EscapedCapacity(maxInput);
        var capacity = 1u;
        while (capacity < (uint)hashedCount * 2) capacity <<= 1;
        var shortCount = (nuint)(512 + rows * 256);
        var tablesBytes = checked(shortCount * 4 + (nuint)pieceCount * 11 + (nuint)capacity * 4 + (nuint)markersFound * 4 + 256 * 4);
        arena = new Arena(checked(tablesBytes + ScratchBytes(worst, maxInput) + 11 * 63));
        pieceOffset = arena.TakeUncleared<int>((nuint)pieceCount);
        pieceLength = arena.TakeUncleared<ushort>((nuint)pieceCount);
        pieceScore = arena.TakeUncleared<float>((nuint)pieceCount);
        pieceType = arena.TakeUncleared<byte>((nuint)pieceCount);
        byteIds = arena.TakeUncleared<int>(256);
        for (var i = 0; i < 256; i++) byteIds[i] = -1;
        table = arena.Take<int>(capacity);
        tableMask = capacity - 1;
        shortIds = arena.Take<int>(shortCount);
        int row = 512;
        for (var b = 0; b < 256; b++)
            if (twoByteRows[b] != 0) { shortIds[256 + b] = row; row += 256; }
        var markerList = arena.TakeUncleared<int>((nuint)markersFound);
        var cursor = blob + HeaderBytes;
        for (var id = 0; id < pieceCount; id++)
        {
            pieceScore[id] = *(float*)cursor;
            pieceType[id] = cursor[4];
            pieceLength[id] = *(ushort*)(cursor + 5);
            pieceOffset[id] = (int)(cursor - blob) + RecordBytes;
            cursor += RecordBytes + pieceLength[id];
            Insert(id);
            if (pieceType[id] == ByteType) byteIds[HexValue(Piece(id)[3]) * 16 + HexValue(Piece(id)[4])] = id;
            if (pieceType[id] == UserDefined) markerList[markerCount++] = id;
            if (CanMerge(pieceType[id])) maxMergeLength = Math.Max(maxMergeLength, pieceLength[id]);
        }
        markers = markerList;
        SortMarkersByLength();

        TakeScratch(worst, maxInput, out escaped, out symbolEnd, out previousSymbol, out heap);
    }

    static nuint EscapedCapacity(int maxInput)
    {
        if ((uint)maxInput > (int.MaxValue - 3) / 3)
            throw new ArgumentOutOfRangeException(nameof(maxInput));
        return (nuint)maxInput * 3 + 3;
    }

    static nuint HeapCapacity(int maxInput)
    {
        return checked(3 * (nuint)maxInput + 2);
    }

    static nuint ScratchBytes(nuint worst, int maxInput) =>
        checked(worst * 9 + HeapCapacity(maxInput) * (nuint)sizeof(Merge));

    void TakeScratch(nuint worst, int maxInput, out byte* bytes, out int* ends, out int* previous, out Merge* merges)
    {
        bytes = arena.TakeUncleared<byte>(worst);
        ends = arena.TakeUncleared<int>(worst);
        previous = arena.TakeUncleared<int>(worst);
        merges = arena.TakeUncleared<Merge>(HeapCapacity(maxInput));
    }

    static bool CanMerge(byte type) => type is not (ControlType or UnknownType or ByteType);

    byte* Piece(int id) => blob + pieceOffset[id];

    static bool IsHex(byte c) => (c >= (byte)'0' && c <= (byte)'9') || ((c | 0x20) >= 'a' && (c | 0x20) <= 'f');

    static InvalidDataException Corrupt(string facts) => Model.Malformed($"corrupt tokenizer blob: {facts}");

    static int HexValue(byte c) => c <= (byte)'9' ? c - '0' : (c | 0x20) - 'a' + 10;

    void SortMarkersByLength()
    {
        for (var i = 1; i < markerCount; i++)
        {
            var id = markers[i];
            var j = i - 1;
            while (j >= 0 && pieceLength[markers[j]] < pieceLength[id]) { markers[j + 1] = markers[j]; j--; }
            markers[j + 1] = id;
        }
    }

    static uint Hash(byte* bytes, int length)
    {
        ulong first, last;
        var h = (ulong)length * 0x9E3779B97F4A7C15UL;
        if (length >= 8)
        {
            first = Unsafe.ReadUnaligned<ulong>(bytes);
            last = Unsafe.ReadUnaligned<ulong>(bytes + length - 8);
            for (var i = 8; i < length - 8; i += 8) h = (h ^ Unsafe.ReadUnaligned<ulong>(bytes + i)) * 0xC2B2AE3D27D4EB4FUL;
        }
        else if (length >= 4)
        {
            first = Unsafe.ReadUnaligned<uint>(bytes);
            last = Unsafe.ReadUnaligned<uint>(bytes + length - 4);
        }
        else
        {
            first = Unsafe.ReadUnaligned<ushort>(bytes);
            last = bytes[length - 1];
        }
        h = (h ^ first) * 0xC2B2AE3D27D4EB4FUL;
        h = (h ^ last) * 0x165667B19E3779F9UL;
        h ^= h >> 29;
        return (uint)((h * 0xC2B2AE3D27D4EB4FUL) >> 32);
    }

    void Insert(int id)
    {
        var n = pieceLength[id];
        if (n == 0) return;
        if (n is 1 or 2)
        {
            var p = Piece(id);
            var index = n == 1 ? p[0] : shortIds[256 + p[0]] + p[1];
            if (shortIds[index] == 0) shortIds[index] = id + 1;
            return;
        }
        var slot = Hash(Piece(id), n) & tableMask;
        while (table[slot] != 0) slot = (slot + 1) & tableMask;
        table[slot] = id + 1;
    }

    int Lookup(byte* bytes, int length)
    {
        if (length == 1) return shortIds[bytes[0]] - 1;
        if (length == 2)
        {
            var row = shortIds[256 + bytes[0]];
            return row != 0 ? shortIds[row + bytes[1]] - 1 : -1;
        }
        var slot = Hash(bytes, length) & tableMask;
        for (int entry; (entry = table[slot]) != 0; slot = (slot + 1) & tableMask)
        {
            var id = entry - 1;
            if (pieceLength[id] == length && new ReadOnlySpan<byte>(Piece(id), length).SequenceEqual(new ReadOnlySpan<byte>(bytes, length))) return id;
        }
        return -1;
    }

    public int Encode(ReadOnlySpan<byte> utf8, Span<int> output, bool leadingSpace = true)
    {
        if (utf8.Length == 0) return 0;
        if (utf8.Length > maxInput) throw new ArgumentException("input exceeds tokenizer capacity");
        var length = Escape(utf8, leadingSpace && addDummyPrefix);
        if (markerCount == 0) return EncodeSegment(0, length, output);
        var written = 0;
        var segment = 0;
        for (var scan = 0; scan < length;)
        {
            var offset = new ReadOnlySpan<byte>(escaped + scan, length - scan).IndexOf((byte)'<');
            if (offset < 0) break;
            var i = scan + offset;
            var marker = MatchMarker(i, length);
            scan = i + 1;
            if (marker < 0) continue;
            written += EncodeSegment(segment, i, output[written..]);
            output[written++] = marker;
            scan = segment = i + pieceLength[marker];
        }
        return written + EncodeSegment(segment, length, output[written..]);
    }

    int Escape(ReadOnlySpan<byte> utf8, bool dummyPrefix)
    {
        var n = dummyPrefix ? WriteSpaceMark(0) : 0;
        var space = utf8.IndexOf((byte)' ');
        var prefix = space < 0 ? utf8 : utf8[..space];
        prefix.CopyTo(new Span<byte>(escaped + n, prefix.Length));
        n += prefix.Length;
        if (space < 0) return n;
        n += WriteSpaceMark(n);
        foreach (var b in utf8[(space + 1)..])
        {
            if (b == (byte)' ') n += WriteSpaceMark(n);
            else escaped[n++] = b;
        }
        return n;
    }

    int WriteSpaceMark(int at)
    {
        escaped[at] = 0xE2;
        escaped[at + 1] = 0x96;
        escaped[at + 2] = 0x81;
        return 3;
    }

    int MatchMarker(int at, int length)
    {
        for (var m = 0; m < markerCount; m++)
        {
            var id = markers[m];
            var n = pieceLength[id];
            if (at + n <= length && new ReadOnlySpan<byte>(escaped + at, n).SequenceEqual(new ReadOnlySpan<byte>(Piece(id), n))) return id;
        }
        return -1;
    }

    static int CodePointLength(byte lead) => lead < 0x80 ? 1 : lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;

    int EncodeSegment(int from, int to, Span<int> output)
    {
        if (from >= to) return 0;
        var heapSize = 0;
        var last = -1;
        for (var i = from; i < to;)
        {
            var end = Math.Min(to, i + CodePointLength(escaped[i]));
            symbolEnd[i] = end;
            previousSymbol[i] = last;
            if (last >= 0) Push(ref heapSize, last, i);
            last = i;
            i = end;
        }

        while (heapSize > 0)
        {
            var best = Pop(ref heapSize);
            var right = symbolEnd[best.Left];
            if (right == 0 || right >= to || symbolEnd[right] != best.RightEnd) continue;
            var end = best.RightEnd;
            symbolEnd[best.Left] = end;
            symbolEnd[right] = 0;
            if (end < to) previousSymbol[end] = best.Left;
            if (previousSymbol[best.Left] >= 0) Push(ref heapSize, previousSymbol[best.Left], best.Left);
            if (end < to) Push(ref heapSize, best.Left, end);
        }

        var count = 0;
        for (var i = from; i < to; i = symbolEnd[i])
        {
            var span = symbolEnd[i] - i;
            var id = Lookup(escaped + i, span);
            if (id >= 0) output[count++] = id;
            else if (byteFallback) for (var b = 0; b < span; b++) output[count++] = byteIds[escaped[i + b]];
            else output[count++] = unknownId;
        }
        return count;
    }

    void Push(ref int size, int left, int right)
    {
        var rightEnd = symbolEnd[right];
        var length = rightEnd - left;
        if (length > maxMergeLength) return;
        var id = Lookup(escaped + left, length);
        if (id < 0 || !CanMerge(pieceType[id])) return;
        var i = size++;
        var entry = new Merge { Score = pieceScore[id], Left = left, RightEnd = rightEnd };
        while (i > 0)
        {
            var parent = (i - 1) / 2;
            if (!Before(entry, heap[parent])) break;
            heap[i] = heap[parent];
            i = parent;
        }
        heap[i] = entry;
    }

    Merge Pop(ref int size)
    {
        var top = heap[0];
        var tail = heap[--size];
        var i = 0;
        for (;;)
        {
            var child = 2 * i + 1;
            if (child >= size) break;
            if (child + 1 < size && Before(heap[child + 1], heap[child])) child++;
            if (!Before(heap[child], tail)) break;
            heap[i] = heap[child];
            i = child;
        }
        if (size > 0) heap[i] = tail;
        return top;
    }

    static bool Before(in Merge a, in Merge b) => a.Score > b.Score || (a.Score == b.Score && a.Left < b.Left);

    internal byte* PiecePointer(int id) => blob + pieceOffset[id];
    internal int PieceByteLength(int id) => pieceLength[id];
    internal static bool PieceStartsWord(byte* piece, int length) =>
        length >= 3 && piece[0] == 0xE2 && piece[1] == 0x96 && piece[2] == 0x81;

    public int Append(int id, Span<byte> output, bool first)
    {
        if (pieceType[id] == ControlType || pieceType[id] == UnknownType) return 0;
        if (pieceType[id] == ByteType)
        {
            output[0] = (byte)(HexValue(Piece(id)[3]) * 16 + HexValue(Piece(id)[4]));
            return 1;
        }
        var n = 0;
        var bytes = Piece(id);
        for (var i = 0; i < pieceLength[id];)
        {
            if (bytes[i] == 0xE2 && i + 2 < pieceLength[id] && bytes[i + 1] == 0x96 && bytes[i + 2] == 0x81)
            {
                if (!(first && addDummyPrefix && i == 0)) output[n++] = (byte)' ';
                i += 3;
            }
            else output[n++] = bytes[i++];
        }
        return n;
    }

    public int PieceCount => pieceCount;

    public string PieceText(int id) => Encoding.UTF8.GetString(Piece(id), pieceLength[id]);

    public bool IsPlain(int id) => pieceType[id] == 0 || pieceType[id] == ByteType;

    public bool IsConstrainable(int id) => pieceType[id] == 0 || pieceType[id] == ByteType;

    public int ConstraintBytes(int id, byte* destination)
    {
        if (!IsConstrainable(id)) return 0;
        if (pieceType[id] == ByteType)
        {
            destination[0] = (byte)(HexValue(Piece(id)[3]) * 16 + HexValue(Piece(id)[4]));
            return 1;
        }
        var n = 0;
        var bytes = Piece(id);
        for (var i = 0; i < pieceLength[id];)
        {
            if (bytes[i] == 0xE2 && i + 2 < pieceLength[id] && bytes[i + 1] == 0x96 && bytes[i + 2] == 0x81) { destination[n++] = (byte)' '; i += 3; }
            else destination[n++] = bytes[i++];
        }
        return n;
    }

    public bool IsStop(int id) => id == EndId || (pieceType[id] == UserDefined && Matches(id, "<|im_end|>"u8));

    bool Matches(int id, ReadOnlySpan<byte> text) =>
        new ReadOnlySpan<byte>(Piece(id), pieceLength[id]).SequenceEqual(text);

    public void Dispose() => arena.Free();
}
