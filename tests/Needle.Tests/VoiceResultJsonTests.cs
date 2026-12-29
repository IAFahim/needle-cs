using System.Text.Json;
using Xunit;

namespace Needle.Tests;

public sealed class VoiceResultJsonTests
{
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void ExpandedCallUnavailableConfidenceStillProducesJson(bool voiceEnvelope, bool hasHead)
    {
        // BatchedSession.ToCallResult deliberately uses NaN for unavailable
        // confidence when ExpandedCalls is non-null. HeadConfidence is null
        // without ConfidenceScratch and NaN when that scratch is present.
        var call = Result(float.NaN, hasHead ? float.NaN : (float?)null, float.NaN);
        using var parsed = JsonDocument.Parse(Serialize(call, voiceEnvelope));
        var root = parsed.RootElement;
        AssertCommon(root, voiceEnvelope);
        Assert.Equal(JsonValueKind.Null, root.GetProperty("confidence").ValueKind);
        Assert.Equal(JsonValueKind.Null, root.GetProperty("confidence_head").ValueKind);
        Assert.Equal(JsonValueKind.Null, root.GetProperty("confidence_decode").ValueKind);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FiniteCallConfidenceRemainsNumeric(bool voiceEnvelope)
    {
        using var parsed = JsonDocument.Parse(Serialize(Result(0.75f, 0.875f, 0.75f), voiceEnvelope));
        var root = parsed.RootElement;
        AssertCommon(root, voiceEnvelope);
        Assert.Equal(0.75, root.GetProperty("confidence").GetDouble());
        Assert.Equal(0.875, root.GetProperty("confidence_head").GetDouble());
        Assert.Equal(0.75, root.GetProperty("confidence_decode").GetDouble());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AbsentCallConfidenceRemainsNull(bool voiceEnvelope)
    {
        using var parsed = JsonDocument.Parse(Serialize(Result(null, null, null), voiceEnvelope));
        var root = parsed.RootElement;
        AssertCommon(root, voiceEnvelope);
        Assert.Equal(JsonValueKind.Null, root.GetProperty("confidence").ValueKind);
        Assert.Equal(JsonValueKind.Null, root.GetProperty("confidence_head").ValueKind);
        Assert.Equal(JsonValueKind.Null, root.GetProperty("confidence_decode").ValueKind);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void ExplicitPublicDtoInfinityConfidenceProducesJsonNull(bool voiceEnvelope, bool positive)
    {
        // A distinct public-DTO control, not a claim that the expanded-call
        // producer emits Infinity. Every JSON confidence must be numeric or null.
        float infinity = positive ? float.PositiveInfinity : float.NegativeInfinity;
        using var first = JsonDocument.Parse(Serialize(Result(infinity, 0.875f, infinity), voiceEnvelope));
        var root = first.RootElement;
        AssertCommon(root, voiceEnvelope);
        Assert.Equal(JsonValueKind.Null, root.GetProperty("confidence").ValueKind);
        Assert.Equal(0.875, root.GetProperty("confidence_head").GetDouble());
        Assert.Equal(JsonValueKind.Null, root.GetProperty("confidence_decode").ValueKind);

        using var second = JsonDocument.Parse(Serialize(Result(0.75f, infinity, 0.75f), voiceEnvelope));
        root = second.RootElement;
        AssertCommon(root, voiceEnvelope);
        Assert.Equal(0.75, root.GetProperty("confidence").GetDouble());
        Assert.Equal(JsonValueKind.Null, root.GetProperty("confidence_head").ValueKind);
        Assert.Equal(0.75, root.GetProperty("confidence_decode").GetDouble());
    }

    static CallResult Result(float? confidence, float? head, float? decode) => new()
    {
        FunctionCalls = new[] { new FunctionCall("set_color", "{\"color\":\"blue\"}") },
        Reasoning = "Change the selected color.",
        Confidence = confidence,
        HeadConfidence = head,
        DecodeConfidence = decode,
        PrefillTokens = 10,
        DecodeTokens = 2,
        TimeToFirstTokenMs = 1.25,
        PrefillTps = 8000,
        DecodeTps = 500,
        TotalMs = 5.25,
    };

    static string Serialize(CallResult call, bool voiceEnvelope) => voiceEnvelope
        ? new VoiceResult
        {
            Call = call,
            Speech = new Transcription
            {
                Text = "Set color to blue.",
                Language = "en",
                TimeToFirstTokenMs = 2.5,
                DecodeTps = 100,
            },
        }.ToJson()
        : call.ToJson();

    static void AssertCommon(JsonElement root, bool voiceEnvelope)
    {
        Assert.True(root.GetProperty("success").GetBoolean());
        Assert.Equal("call", root.GetProperty("type").GetString());
        var calls = root.GetProperty("function_calls");
        Assert.Equal(1, calls.GetArrayLength());
        Assert.Equal("set_color", calls[0].GetProperty("name").GetString());
        Assert.Equal("blue", calls[0].GetProperty("arguments").GetProperty("color").GetString());
        Assert.Equal(0, root.GetProperty("suppressed_calls").GetArrayLength());
        Assert.Equal("Change the selected color.", root.GetProperty("reasoning").GetString());
        Assert.Equal(10, root.GetProperty("prefill_tokens").GetInt32());
        Assert.Equal(2, root.GetProperty("decode_tokens").GetInt32());
        Assert.Equal(1.25, root.GetProperty("time_to_first_token_ms").GetDouble());
        Assert.Equal(8000.0, root.GetProperty("prefill_tps").GetDouble());
        Assert.Equal(500.0, root.GetProperty("decode_tps").GetDouble());
        Assert.Equal(5.25, root.GetProperty("total_time_ms").GetDouble());
        if (!voiceEnvelope) return;
        Assert.Equal("Set color to blue.", root.GetProperty("audio_text").GetString());
        Assert.Equal("en", root.GetProperty("audio_language").GetString());
        Assert.Equal(2.5, root.GetProperty("audio_ttft_ms").GetDouble());
        Assert.Equal(100.0, root.GetProperty("audio_decode_tps").GetDouble());
    }
}
