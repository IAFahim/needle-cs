using System;
using System.Text;
using Xunit;

namespace Needle.Tests;

public class EscapedJsonKeysTests
{
    const string Schema = "[{\"name\":\"pick\",\"description\":\"Pick a value\",\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":[]}}]";

    [Theory]
    [InlineData("room\\\"name", "room\"name")]
    [InlineData("path\\\\leaf", "path\\leaf")]
    [InlineData("r\\u006fom", "room")]
    [InlineData("a\\t\\n\\r\\b\\f\\/\\u0000z", "a\t\n\r\b\f/\0z")]
    [InlineData("caf\\u00e9-\\ud83d\\ude00", "café-😀")]
    [InlineData("\\u0022", "\"")]
    [InlineData("\\u005c", "\\")]
    [InlineData("界\\u0061😀\\u20ac", "界a😀€")]
    public void CallGettersFindDecodedKeyNamesAndKeepRawValues(string escaped, string decoded)
    {
        var json = "{\"" + escaped + "\":\"say \\\"hi\\\"\\n\", \"plain\":17}";
        using var fake = FakeCalls.Of(Schema, ("pick", json));
        var call = fake.Answer.Calls[0];
        byte[] utf8 = Encoding.UTF8.GetBytes(decoded);
        Assert.True(call.TryGet(decoded, out var byChars));
        Assert.True(call.TryGet(utf8, out var byBytes));
        Assert.True(byChars.Bytes.SequenceEqual("say \\\"hi\\\"\\n"u8));
        Assert.True(byChars.Bytes.SequenceEqual(byBytes.Bytes));
        Span<byte> valueBuffer = stackalloc byte[32];
        Assert.True(call.TryGetString(decoded, valueBuffer, out int written));
        Assert.True(valueBuffer[..written].SequenceEqual("say \"hi\"\n"u8));
        Assert.False(call.TryGet(escaped, out _));
        Assert.False(call.TryGet(Encoding.UTF8.GetBytes(escaped), out _));
        Assert.True(call.TryGetInt32("plain", out int plain));
        Assert.Equal(17, plain);
        Assert.False(call.TryGet("missing", out _));
    }

    [Theory]
    [InlineData("\\q", "q")]
    [InlineData("\\ud800", "\ufffd")]
    [InlineData("\\udc00", "\ufffd")]
    [InlineData("\\ud800\\u0041", "\ufffdA")]
    [InlineData("\\u12xz", "x")]
    [InlineData("\\u123", "123")]
    [InlineData("\\u", "u")]
    public void MalformedEscapedNamesDoNotMatchAliasesOrRawSpelling(string escaped, string alias)
    {
        byte[] json = Encoding.UTF8.GetBytes("{\"" + escaped + "\":1,\"plain\":\"say \\\"hi\\\"\\u00e9\"}");
        Assert.False(JsonArgs.TryFind(json, alias.AsSpan(), out _, out _));
        Assert.False(JsonArgs.TryFind(json, Encoding.UTF8.GetBytes(alias), out _, out _));
        Assert.False(JsonArgs.TryFind(json, escaped.AsSpan(), out _, out _));
        Assert.False(JsonArgs.TryFind(json, Encoding.UTF8.GetBytes(escaped), out _, out _));

        Assert.True(JsonArgs.TryFind(json, "plain"u8, out var raw, out bool isString));
        Assert.True(isString);
        Assert.True(raw.SequenceEqual("say \\\"hi\\\"\\u00e9"u8));
        Span<byte> decoded = stackalloc byte[32];
        Assert.True(JsonArgs.TryUnescape(raw, decoded, out int written));
        Assert.True(decoded[..written].SequenceEqual("say \"hi\"é"u8));
    }

    [Fact]
    public void LongEscapedNamesDoNotAllocateForEitherGetterOrNegativeLookup()
    {
        var prefix = new string('é', 300);
        var suffix = new string('界', 300);
        var escaped = prefix + "\\u0022" + suffix + "\\ud83d\\ude00";
        var decoded = prefix + "\"" + suffix + "😀";
        byte[] utf8 = Encoding.UTF8.GetBytes(decoded);
        byte[] rawUtf8 = Encoding.UTF8.GetBytes(escaped);
        using var fake = FakeCalls.Of(Schema, ("pick", "{\"plain\":17,\"" + escaped + "\":42}"));
        var call = fake.Answer.Calls[0];
        Assert.True(Checks(call, decoded, utf8, escaped, rawUtf8));
        for (int i = 0; i < 100; i++) Assert.True(Checks(call, decoded, utf8, escaped, rawUtf8));
        bool all = true;
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 300; i++) all &= Checks(call, decoded, utf8, escaped, rawUtf8);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.True(all);
        Assert.Equal(0L, allocated);
    }

    static bool Checks(Call call, string decoded, ReadOnlySpan<byte> utf8, string escaped, ReadOnlySpan<byte> rawUtf8)
    {
        return call.TryGet(decoded, out var a) && a.Bytes.SequenceEqual("42"u8)
            && call.TryGet(utf8, out var b) && b.Bytes.SequenceEqual("42"u8)
            && !call.TryGet(escaped, out _) && !call.TryGet(rawUtf8, out _)
            && call.TryGet("plain", out var p) && p.Bytes.SequenceEqual("17"u8)
            && call.TryGet("plain"u8, out var q) && q.Bytes.SequenceEqual("17"u8);
    }
}
