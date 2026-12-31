using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using Needle.Experimental.Peel;

namespace Needle.Cli;

internal static class PeelRecognize
{
    internal const string Usage = "needle peel-recognize <local-71mb-dir> <audio-file> (--pcm-f32le|--wav)";
    private const int MaxWavMetadata = 65536;
    private const int MaxWavBytes = 44 + 2 * PeelRecognizer.MaximumSamples + MaxWavMetadata;

    internal static int Help(TextWriter output)
    {
        output.WriteLine(Usage);
        output.WriteLine("Experimental offline greedy recognition, explicitly pinned local Peel Listen 1 INT8.");
        output.WriteLine("Raw normalized float32 LE mono16k PCM or strict PCM16 mono16k RIFF/WAVE; no resampling.");
        output.WriteLine("One JSON result with raw model text, local display formatting, and local token frame indices.");
        output.WriteLine("No downloads and no change to Whistle. Requires opt-in experimental build.");
        return 0;
    }

    internal static int Run(string[] args, TextWriter output, TextWriter error)
    {
        using var cancellation = new CancellationTokenSource();
        ConsoleCancelEventHandler handler = (_, e) => { e.Cancel = true; cancellation.Cancel(); };
        Console.CancelKeyPress += handler;
        try { return Run(args, output, error, cancellation.Token); }
        finally { Console.CancelKeyPress -= handler; }
    }

    internal static int Run(string[] args, TextWriter output, TextWriter error, CancellationToken cancellation)
    {
        if (args.Length != 3 || (args[2] != "--pcm-f32le" && args[2] != "--wav"))
        {
            error.WriteLine(Usage);
            return 2;
        }
        try
        {
            cancellation.ThrowIfCancellationRequested();
            float[] pcm = args[2] == "--wav" ? ReadWav(args[1], cancellation) : ReadPcm(args[1], cancellation);
            string[] tokens = PeelCheck.ReadPinnedTokens(args[0]);
            cancellation.ThrowIfCancellationRequested();
            var recognizer = PeelRecognizer.Open(args[0], cancellation);
            PeelRecognitionResult result = recognizer.Recognize(pcm, cancellation);
            string document = Format(result, tokens, cancellation);
            cancellation.ThrowIfCancellationRequested();
            output.WriteLine(document);
            return 0;
        }
        catch (OperationCanceledException) when (cancellation.IsCancellationRequested)
        {
            error.WriteLine("peel-recognize: canceled");
            return 130;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidDataException or ArgumentException or InvalidOperationException or OverflowException or PlatformNotSupportedException)
        {
            error.WriteLine($"peel-recognize: {e.GetType().Name}: {e.Message}");
            return 1;
        }
    }

    private static int BoundedLength(FileStream stream, int maximum)
    {
        long length = stream.Length;
        if (length < 0 || length > maximum) throw new InvalidDataException("Audio file outside byte bound.");
        return checked((int)length);
    }

    private static void ReadBytes(FileStream stream, Span<byte> buffer, CancellationToken cancellation)
    {
        for (int offset = 0; offset < buffer.Length;)
        {
            cancellation.ThrowIfCancellationRequested();
            int n = stream.Read(buffer.Slice(offset, Math.Min(65536, buffer.Length - offset)));
            cancellation.ThrowIfCancellationRequested();
            if (n == 0) throw new InvalidDataException("Truncated audio file.");
            offset += n;
        }
    }

    private static void ReadBuffer(FileStream stream, Span<byte> buffer, CancellationToken cancellation)
    {
        ReadBytes(stream, buffer, cancellation);
        cancellation.ThrowIfCancellationRequested();
        int trailing = stream.ReadByte();
        cancellation.ThrowIfCancellationRequested();
        if (trailing != -1) throw new InvalidDataException("Audio file length changed.");
    }

    private static int Samples(int byteCount, int sampleBytes)
    {
        if (byteCount % sampleBytes != 0) throw new InvalidDataException("Incomplete PCM sample.");
        int samples = byteCount / sampleBytes;
        if (samples < PeelRecognizer.MinimumSamples || samples > PeelRecognizer.MaximumSamples)
            throw new InvalidDataException("Normalized mono16k sample count outside supported bounds.");
        return samples;
    }

    internal static float[] ReadPcm(string path, CancellationToken cancellation)
    {
        cancellation.ThrowIfCancellationRequested();
        float[] pcm;
        int length;
        using (var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            length = BoundedLength(stream, sizeof(float) * PeelRecognizer.MaximumSamples);
            pcm = new float[(length + sizeof(float) - 1) / sizeof(float)];
            ReadBuffer(stream, MemoryMarshal.AsBytes(pcm.AsSpan())[..length], cancellation);
        }
        int count = Samples(length, sizeof(float));
        Span<byte> bytes = MemoryMarshal.AsBytes(pcm.AsSpan());
        for (int i = 0; i < count; i++)
        {
            if ((i & 1023) == 0) cancellation.ThrowIfCancellationRequested();
            float value = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(i * 4, 4)));
            if (!float.IsFinite(value) || value < -1f || value > 1f)
                throw new InvalidDataException("PCM must contain finite normalized float32 samples.");
            pcm[i] = value;
        }
        return pcm;
    }

    private static bool IsMonoPcm16Format(ReadOnlySpan<byte> chunk) =>
        chunk.Length == 16 &&
        BinaryPrimitives.ReadUInt16LittleEndian(chunk[..2]) == 1 &&
        BinaryPrimitives.ReadUInt16LittleEndian(chunk.Slice(2,2)) == 1 &&
        BinaryPrimitives.ReadUInt32LittleEndian(chunk.Slice(4,4)) == PeelRecognizer.SampleRate &&
        BinaryPrimitives.ReadUInt32LittleEndian(chunk.Slice(8,4)) == 2 * PeelRecognizer.SampleRate &&
        BinaryPrimitives.ReadUInt16LittleEndian(chunk.Slice(12,2)) == 2 &&
        BinaryPrimitives.ReadUInt16LittleEndian(chunk.Slice(14,2)) == 16;

    private static bool TryCanonicalWav(ReadOnlySpan<byte> prefix, int length, out int count)
    {
        count = 0;
        if (prefix.Length != 44 || !prefix[..4].SequenceEqual("RIFF"u8) ||
            BinaryPrimitives.ReadUInt32LittleEndian(prefix.Slice(4,4)) != length - 8 ||
            !prefix.Slice(8,4).SequenceEqual("WAVE"u8) ||
            !prefix.Slice(12,4).SequenceEqual("fmt "u8) ||
            BinaryPrimitives.ReadUInt32LittleEndian(prefix.Slice(16,4)) != 16 ||
            !IsMonoPcm16Format(prefix.Slice(20,16)) ||
            !prefix.Slice(36,4).SequenceEqual("data"u8))
            return false;
        int size = length - 44;
        if (BinaryPrimitives.ReadUInt32LittleEndian(prefix.Slice(40,4)) != size ||
            (size & 1) != 0 || size / 2 < PeelRecognizer.MinimumSamples || size / 2 > PeelRecognizer.MaximumSamples)
            return false;
        count = size / 2;
        return true;
    }

    internal static float[] ReadWav(string path, CancellationToken cancellation)
    {
        cancellation.ThrowIfCancellationRequested();
        float[]? canonicalPcm = null;
        byte[]? bytes = null;
        using (var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            int length = BoundedLength(stream, MaxWavBytes);
            Span<byte> prefix = stackalloc byte[Math.Min(length, 44)];
            ReadBytes(stream, prefix, cancellation);
            if (TryCanonicalWav(prefix, length, out int canonicalCount))
            {
                canonicalPcm = new float[canonicalCount];
                ReadBuffer(stream, MemoryMarshal.AsBytes(canonicalPcm.AsSpan())[..(canonicalCount * sizeof(short))], cancellation);
            }
            else
            {
                bytes = new byte[length];
                prefix.CopyTo(bytes);
                ReadBuffer(stream, bytes.AsSpan(prefix.Length), cancellation);
            }
        }
        if (canonicalPcm is not null)
        {
            cancellation.ThrowIfCancellationRequested();
            Span<byte> raw = MemoryMarshal.AsBytes(canonicalPcm.AsSpan());
            for (int i = canonicalPcm.Length - 1; i >= 0; i--)
            {
                if ((i & 1023) == 0) cancellation.ThrowIfCancellationRequested();
                canonicalPcm[i] = BinaryPrimitives.ReadInt16LittleEndian(raw.Slice(i * sizeof(short), sizeof(short))) / 32768f;
            }
            return canonicalPcm;
        }
        ReadOnlySpan<byte> b = bytes!;
        if (b.Length < 44 || !b[..4].SequenceEqual("RIFF"u8) || !b.Slice(8,4).SequenceEqual("WAVE"u8) ||
            BinaryPrimitives.ReadUInt32LittleEndian(b.Slice(4,4)) != b.Length - 8)
            throw new InvalidDataException("Expected exact bounded RIFF/WAVE length.");
        bool formatSeen = false, dataSeen = false;
        int dataOffset = 0, dataBytes = 0, metadataBytes = 0, chunks = 0, offset = 12;
        while (offset < b.Length)
        {
            cancellation.ThrowIfCancellationRequested();
            if (++chunks > 64 || b.Length - offset < 8) throw new InvalidDataException("WAV chunk count/header bound.");
            var kind = b.Slice(offset,4);
            uint length = BinaryPrimitives.ReadUInt32LittleEndian(b.Slice(offset+4,4));
            int start = offset+8;
            if (length > b.Length-start) throw new InvalidDataException("Truncated WAV chunk.");
            int size = checked((int)length);
            int padded = checked(size + (size & 1));
            if (padded > b.Length-start) throw new InvalidDataException("Missing WAV chunk padding.");
            var chunk = b.Slice(start,size);
            if (kind.SequenceEqual("fmt "u8))
            {
                if (formatSeen || dataSeen || !IsMonoPcm16Format(chunk))
                    throw new InvalidDataException("Expected one PCM16 mono 16 kHz fmt chunk.");
                formatSeen = true;
            }
            else if (kind.SequenceEqual("data"u8))
            {
                if (!formatSeen || dataSeen) throw new InvalidDataException("Expected one WAV data chunk after fmt.");
                Samples(size, 2);
                dataSeen = true;
                dataOffset = start;
                dataBytes = size;
            }
            else
            {
                if (!kind.SequenceEqual("LIST"u8) && !kind.SequenceEqual("JUNK"u8))
                    throw new InvalidDataException("Unsupported WAV ancillary chunk.");
                metadataBytes = checked(metadataBytes + padded + 8);
                if (metadataBytes > MaxWavMetadata) throw new InvalidDataException("WAV metadata outside byte bound.");
            }
            offset = start + padded;
        }
        if (!formatSeen || !dataSeen || offset != b.Length)
            throw new InvalidDataException("Missing or malformed WAV PCM data.");
        int count = Samples(dataBytes, 2);
        float[] pcm = new float[count];
        for (int i = 0; i < count; i++)
        {
            if ((i & 1023) == 0) cancellation.ThrowIfCancellationRequested();
            pcm[i] = BinaryPrimitives.ReadInt16LittleEndian(b.Slice(dataOffset + i*2,2)) / 32768f;
        }
        return pcm;
    }

    private static void TrimEndSpaces(StringBuilder text)
    {
        while (text.Length > 0 && text[text.Length-1] == ' ') text.Length--;
    }

    private static void CapitalizeLastWord(StringBuilder text, bool upper)
    {
        int end = text.Length, start = end;
        while (start > 0 && (char.IsAsciiLetterOrDigit(text[start-1]) || text[start-1]=='\'')) start--;
        if (start == end) { text.Append(upper ? "<upp>" : "<cap>"); return; }
        for (int i = start; i < end; i++)
        {
            if (!char.IsAsciiLetter(text[i])) continue;
            text[i] = char.ToUpperInvariant(text[i]);
            if (!upper) return;
        }
    }

    internal static string Format(PeelRecognitionResult result, string[] vocabulary, CancellationToken cancellation)
    {
        if (vocabulary.Length != PeelCheck.TokenCount || result.EncoderFrames < 1 ||
            result.EncoderFrames > 748 || result.Tokens.Length > result.EncoderFrames)
            throw new InvalidDataException("Unexpected recognition result bounds.");
        var raw = new StringBuilder();
        var display = new StringBuilder();
        var pieces = new string[result.Tokens.Length];
        int previousFrame = -1;
        for (int i = 0; i < pieces.Length; i++)
        {
            cancellation.ThrowIfCancellationRequested();
            PeelToken token = result.Tokens.Span[i];
            int id = token.TokenId;
            if (id <= 0 || id >= vocabulary.Length || id == 7 ||
                token.LocalEncoderFrame <= previousFrame || token.LocalEncoderFrame >= result.EncoderFrames)
                throw new InvalidDataException("Unexpected recognition token/frame.");
            previousFrame = token.LocalEncoderFrame;
            string piece = vocabulary[id].Replace('▁',' ');
            pieces[i] = piece;
            if (id >= 2 && id <= 6)
            {
                TrimEndSpaces(raw);
                TrimEndSpaces(display);
            }
            raw.Append(piece);
            switch (id)
            {
                case 1: break;
                case 2: display.Append('.'); break;
                case 3: display.Append(','); break;
                case 4: display.Append('?'); break;
                case 5: CapitalizeLastWord(display, false); break;
                case 6: CapitalizeLastWord(display, true); break;
                default: display.Append(piece); break;
            }
        }
        using var buffer = new MemoryStream();
        using (var json = new Utf8JsonWriter(buffer))
        {
            json.WriteStartObject();
            json.WriteString("model_revision", PeelCheck.Revision);
            json.WriteString("decoder", "experimental_greedy");
            json.WriteString("raw_text", raw.ToString().Trim());
            json.WriteString("text", display.ToString().Trim());
            json.WriteString("text_format", "local_punctuation_and_case_markers");
            json.WriteNumber("local_encoder_frames", result.EncoderFrames);
            json.WriteStartArray("tokens");
            for (int i = 0; i < pieces.Length; i++)
            {
                cancellation.ThrowIfCancellationRequested();
                var token = result.Tokens.Span[i];
                json.WriteStartObject();
                json.WriteNumber("id", token.TokenId);
                json.WriteString("piece", pieces[i]);
                json.WriteNumber("local_frame", token.LocalEncoderFrame);
                json.WriteNumber("local_seconds", token.LocalEncoderFrame / 25.0);
                json.WriteEndObject();
            }
            json.WriteEndArray();
            json.WriteEndObject();
            json.Flush();
        }
        return Encoding.UTF8.GetString(buffer.GetBuffer(),0,checked((int)buffer.Length));
    }
}
