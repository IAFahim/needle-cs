using System.IO;
using Xunit;

namespace Needle.Tests;

public sealed class TranscriberSpeechTestsOutputLimit
{
    [Fact]
    public void SpeechTooLargeForTheFirstWordIsNotReportedAsSilence()
    {
        using var model = SpeechModel.Open(Path.Combine(Assets.Root, "ref/hf/whistle/whistle.cact"));
        var pcm = Wav.Read(Path.Combine(Assets.Root, "ref/audio/record.wav"));

        using (var reference = model.Transcriber(new TranscriberOptions { Threads = 2 }))
        {
            var decoded = reference.Transcribe(pcm);
            Assert.True(decoded.Ok);
            Assert.False(decoded.Truncated);
            Assert.True(decoded.Language.Equals("en"));
            Assert.Equal("In one short sentence, what is the speed of sound at sea level?", decoded.Text.ToString());
        }

        using (var boundary = model.Transcriber(new TranscriberOptions { Threads = 2, MaxTextBytes = 2 }))
        {
            var prefix = boundary.Transcribe(pcm, "en"u8);
            Assert.True(prefix.Truncated);
            Assert.Equal("In", prefix.Text.ToString());
            Assert.Equal(TranscriptKind.Speech, prefix.Kind);
            Assert.Equal(TranscriptWhy.None, prefix.Why);
            Assert.True(prefix.Ok);
        }

        using var tiny = model.Transcriber(new TranscriberOptions { Threads = 2, MaxTextBytes = 1 });
        var silence = tiny.Transcribe(new float[Wav.SampleRate], "en"u8);
        Assert.Equal(TranscriptKind.Silence, silence.Kind);
        Assert.Equal(TranscriptWhy.Silence, silence.Why);
        Assert.False(silence.Truncated);
        Assert.True(silence.Text.IsEmpty);

        var truncated = tiny.Transcribe(pcm, "en"u8);
        Assert.True(truncated.Truncated);
        Assert.True(truncated.Text.IsEmpty);
        Assert.False(truncated.Ok);
        Assert.Equal(TranscriptKind.Failed, truncated.Kind);
        Assert.Equal(TranscriptWhy.Failed, truncated.Why);
    }
}
