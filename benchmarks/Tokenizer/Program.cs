using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Needle;

internal static unsafe class Program
{
    const int Capacity = 65536;
    static readonly string[] Commands = {
        "set the light in the kitchen to fifty percent",
        "move the blue unit to grid position 12 and stop",
        "find the next train from the central station",
        "schedule a meeting with the team for Friday morning",
        "<|user|> what is the temperature in Dhaka? <|end|>",
        "{\"name\":\"set_volume\",\"arguments\":{\"level\":23}}",
    };

    static byte[] Blob(out int count)
    {
        var pieces = new List<(string Piece, float Score, byte Kind)>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        void Add(string text, float score, byte kind) { if (seen.Add(text)) pieces.Add((text, score, kind)); }
        Add("<pad>",0,2); Add("</s>",0,2); Add("<s>",0,2); Add("<unk>",0,1);
        for (var b = 0; b < 256; b++) Add($"<0x{b:X2}>", 0, 4);
        for (var b = 33; b < 127; b++) Add(((char)b).ToString(), 0, 0);
        Add("<|user|>", 0, 3); Add("<|end|>", 0, 3); Add("<|u", 0, 3); Add("▁", 0, 0);
        var r = new Random(101);
        foreach (var text in Commands)
        {
            var escaped = text.Replace(' ', '▁');
            for (var len = 2; len <= 8; len++)
                for (var start = 0; start + len <= escaped.Length; start++)
                    Add(escaped.Substring(start, len), r.Next(8), 0);
        }
        for (int n = 1; n <= 64; n++) Add(new string('a', n), n, 0);
        for (int n = 1; n <= 15; n++) Add(new string('▁', n), n, 0);
        count = pieces.Count;
        using var stream = new MemoryStream();
        using var w = new BinaryWriter(stream);
        w.Write(count); w.Write(0); w.Write(1); w.Write(2); w.Write(3);
        w.Write((byte)1); w.Write((byte)1); w.Write((ushort)0);
        foreach (var (text, score, kind) in pieces)
        {
            var raw = Encoding.UTF8.GetBytes(text);
            w.Write(score); w.Write(kind); w.Write(checked((ushort)raw.Length)); w.Write(raw);
        }
        return stream.ToArray();
    }

    static void Set(Model model, string field, object value) =>
        typeof(Model).GetField(field, BindingFlags.NonPublic | BindingFlags.Instance)!.SetValue(model, value);

    static int Main(string[] args)
    {
        if (!Mem.CountersEnabled) { Console.Error.WriteLine("Build with -p:NeedleAllocCounters=true."); return 1; }
        var blob = Blob(out var count);
        var ids = new int[Capacity * 3 + 3];
        fixed (byte* start = blob)
        {
            var model = (Model)RuntimeHelpers.GetUninitializedObject(typeof(Model));
            var header = stackalloc uint[49];
            new Span<uint>(header, 49).Clear(); header[5] = (uint)count;
            Set(model, "Geometry", new Geometry(header, null, null));
            Set(model, "TokenizerBlob", Pointer.Box(start, typeof(byte*)));
            Set(model, "TokenizerLength", (nuint)blob.Length);
            using var actual = args.Length > 1 ? Model.Open(args[1], false) : null;
            if (actual != null) { model = actual; count = actual.VocabSize; }
            var begin = Mem.AllocatedBytes;
            using var own = new Tokenizer(model, Capacity);
            Console.WriteLine($"vocab={count} standalone_native={Mem.AllocatedBytes - begin}");
            using var vocab = new Vocabulary(model);
            begin = Mem.AllocatedBytes;
            using var shared = new Tokenizer(vocab, Capacity);
            Console.WriteLine($"shared_native={Mem.AllocatedBytes - begin}");
            if (args.Length != 0 && args[0] == "parity")
            {
                using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                var r = new Random(1009);
                var other = new int[ids.Length];
                var n = 0;
                void Check(byte[] input, bool prefix)
                {
                    int a = own.Encode(input, ids, prefix), b = shared.Encode(input, other, prefix);
                    if (a != b || !ids.AsSpan(0, a).SequenceEqual(other.AsSpan(0, b)))
                        throw new Exception($"standalone/shared mismatch in input {n}");
                    hash.AppendData(BitConverter.GetBytes(a));
                    hash.AppendData(MemoryMarshal.AsBytes(ids.AsSpan(0, a))); n++;
                }
                var alphabet = Encoding.UTF8.GetBytes(" abcd<>|▁é🙂\t\r\n");
                for (var i = 0; i < 6000; i++)
                {
                    var input = new byte[r.Next(257)];
                    for (int j = 0; j < input.Length; j++)
                        input[j] = i % 4 == 0 ? (byte)r.Next(256) : alphabet[r.Next(alphabet.Length)];
                    Check(input, false); Check(input, true);
                }
                foreach (string s in Commands) Check(Encoding.UTF8.GetBytes(s), true);
                foreach (byte v in new byte[]{(byte)'a', (byte)' ', 0xf0, 0xff})
                {
                    var input = new byte[Capacity]; Array.Fill(input, v); Check(input, true);
                    for (var i = 0; i < input.Length; i += 2) input[i] = 0xc0;
                    Check(input, true);
                }
                var digest = Convert.ToHexString(hash.GetHashAndReset());
                Console.WriteLine($"cross_revision_samples={n} id_stream_sha256={digest}");
                if (actual == null && digest != "209F00BF8F48B0446CA06CFE50AE5780F100872790666CB02FC4D2091A212A23")
                    throw new Exception("Synthetic corpus token IDs differ from baseline 0205ee0.");
            }
            else
            {
                static byte[][] ToInputs(string[] text) => Array.ConvertAll(text, Encoding.UTF8.GetBytes);
                Time("commands", ToInputs(Commands), 8000, shared, ids);
                Time("dense", ToInputs(new[] {new string('a', 2048), new string(' ', 2048)}), 90, shared, ids);
                Time("literal", ToInputs(new[] {new string('z', 1024)}), 500, shared, ids);
            }
        }
        return 0;
    }

    static void Time(string name, byte[][] inputs, int iterations, Tokenizer t, int[] ids)
    {
        for (var i = 0; i < 8; i++) foreach (var b in inputs) t.Encode(b, ids);
        long check = 0, gc = GC.GetAllocatedBytesForCurrentThread(), native = Mem.AllocatedBytes;
        var start = Stopwatch.GetTimestamp();
        for (var i = 0; i < iterations; i++)
            foreach (var b in inputs) { int n = t.Encode(b, ids); check += n + ids[n - 1]; }
        var elapsed = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
        gc = GC.GetAllocatedBytesForCurrentThread() - gc; native = Mem.AllocatedBytes - native;
        Console.WriteLine($"{name} us_per_encode={elapsed / (iterations * inputs.Length):F4} gc_bytes={gc} native_bytes={native} check={check}");
    }
}
