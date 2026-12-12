using System;
using System.Reflection;
using System.Threading;
using Xunit;

namespace Needle.Tests;

public sealed class VoiceParkChannelTests
{
    [Fact]
    public void QueuedUtteranceDoesNotEnterWait()
    {
        var host = new VoiceHost();
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic;
        var voiceField = typeof(VoiceHost).GetField("channel", flags)!;
        var hubField = typeof(VoiceHost).GetField("hubChannel", flags)!;
        var park = typeof(VoiceHost).GetMethod("Park", flags)!.CreateDelegate<Action>(host);
        var hub = NeedleChannel.Allocate();
        try
        {
            var voice = VoiceChannel.Allocate(8, NeedleChannel.DefaultCapacity);
            voiceField.SetValue(host, voice);
            hubField.SetValue(host, hub);
            Assert.True(voice.WriteAudio(new[] { 0.25f, -0.5f, 0.125f }));
            Assert.True(voice.TryEndUtterance(out var accepted));

            Exception? failure = null;
            bool parked = false, interruptStillPending = false;
            var worker = new Thread(() =>
            {
                try
                {
                    Thread.CurrentThread.Interrupt();
                    try { park(); }
                    catch (ThreadInterruptedException) { parked = true; }
                    try { Thread.Sleep(1); }
                    catch (ThreadInterruptedException) { interruptStillPending = true; }
                }
                catch (Exception e) { failure = e; }
            });
            worker.Start();
            worker.Join();

            Assert.Null(failure);
            Assert.False(parked);
            Assert.True(interruptStillPending);
            Assert.True(voice.TryTakeWork(out var work, out _));
            Assert.Equal(accepted, work.Utterance);
            Assert.Equal(new[] { 0.25f, -0.5f, 0.125f }, voice.SlotPcm(work.Slot, work.Length).ToArray());
            voice.FreeSlot(work.Slot);
            Assert.False(voice.TryTakeWork(out _, out _));
        }
        finally
        {
            host.Dispose();
            hub.Free();
        }
    }
}
