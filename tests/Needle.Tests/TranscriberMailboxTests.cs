using System;
using System.Reflection;
using System.Runtime.CompilerServices;
using Xunit;

namespace Needle.Tests;

public sealed class TranscriberMailboxTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PostedRefusalCannotBeTakenAfterASynchronousReplacementOrKeywordChange(bool keywords)
    {
        var state = (TranscriberState)RuntimeHelpers.GetUninitializedObject(typeof(TranscriberState));
        var whistle = (Whistle)RuntimeHelpers.GetUninitializedObject(typeof(Whistle));
        typeof(TranscriberState).GetField(nameof(TranscriberState.Whistle))!.SetValue(state, whistle);
        HandleTable<TranscriberState>.Add(state, out var slot, out var generation);
        try
        {
            var ctor = typeof(Transcriber).GetConstructor(BindingFlags.Instance | BindingFlags.NonPublic, null, new[] { typeof(int), typeof(int) }, null)!;
            var ears = (Transcriber)ctor.Invoke(new object[] { slot, generation });
            var pcm = new[] { 1f };
            Assert.True(ears.TryPost(pcm, 0));
            Assert.False(ears.IsBusy);
            if (keywords)
            {
                ears.SetKeywords("one");
                Assert.Throws<InvalidOperationException>(() => { ears.Take(); });
            }
            else
            {
                var current = ears.Transcribe(pcm, 1);
                Assert.Equal(TranscriptWhy.BadSampleRate, current.Why);
                Assert.Equal(1d, current.AudioSeconds);
                Assert.False(ears.TryTake(out _));
                Assert.Equal(1d, current.AudioSeconds);
            }
            Assert.True(ears.TryPost(pcm, 0));
            Assert.True(ears.TryTake(out var refusal));
            Assert.Equal(TranscriptWhy.BadSampleRate, refusal.Why);
            Assert.Equal(0d, refusal.AudioSeconds);
            Assert.False(ears.TryTake(out _));

            ears.Post(pcm, 0);
            var taken = ears.Take();
            Assert.Equal(TranscriptWhy.BadSampleRate, taken.Why);
            Assert.Equal(0d, taken.AudioSeconds);
            Assert.False(ears.TryTake(out _));
        }
        finally
        {
            HandleTable<TranscriberState>.Remove(slot, generation);
            state.StopMailbox();
        }
    }
}
