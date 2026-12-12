using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using Xunit;
using Xunit.Abstractions;
using Stopwatch = System.Diagnostics.Stopwatch;

namespace Needle.Tests;

public sealed unsafe class VoiceParkChannelTests(ITestOutputHelper output)
{
    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "channel")]
    private static extern ref VoiceChannel Channel(VoiceHost host);

    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "hubChannel")]
    private static extern ref NeedleChannel HubChannel(VoiceHost host);

    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "worker")]
    private static extern ref Thread? Worker(VoiceHost host);

    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "gate")]
    private static extern ref object Gate(VoiceHost host);

    [UnsafeAccessor(UnsafeAccessorKind.Method, Name = "Park")]
    private static extern void Park(VoiceHost host);

    [UnsafeAccessor(UnsafeAccessorKind.StaticMethod, Name = "WakeTrampoline")]
    private static extern void WakeTrampoline(VoiceHost? hostType, void* state);

    private struct WakeProbe
    {
        public nint HostHandle;
        public int Pulses;
    }

    private static void RecordWake(void* state)
    {
        var probe = (WakeProbe*)state;
        probe->Pulses++;
        WakeTrampoline(null, (void*)probe->HostHandle);
    }

    [Fact]
    public void QueuedUtteranceDoesNotEnterWait()
    {
        var host = new VoiceHost();
        var hub = NeedleChannel.Allocate();
        try
        {
            var voice = VoiceChannel.Allocate(8, NeedleChannel.DefaultCapacity);
            Channel(host) = voice;
            HubChannel(host) = hub;
            Assert.True(voice.WriteAudio(new[] { 0.25f, -0.5f, 0.125f }));
            Assert.True(voice.TryEndUtterance(out var accepted));

            Exception? failure = null;
            bool parked = false, interruptStillPending = false;
            var worker = new Thread(() =>
            {
                try
                {
                    Thread.CurrentThread.Interrupt();
                    try { Park(host); }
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

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void SleepingWorkerPicksUpEachSubmittedUtterancePromptly(int utteranceCount)
    {
        var host = new VoiceHost();
        var hub = NeedleChannel.Allocate();
        var hostHandle = GCHandle.Alloc(host);
        var wake = new WakeProbe { HostHandle = GCHandle.ToIntPtr(hostHandle) };
        try
        {
            var voice = VoiceChannel.Allocate(2, 2);
            Channel(host) = voice;
            HubChannel(host) = hub;
            voice.SetWake(&RecordWake, &wake);

            float[][] clips = [[0.25f, -0.5f, 0.125f], [-0.75f, 0.5f]];
            var submittedIds = new ulong[utteranceCount];
            var submittedAt = new long[utteranceCount];
            var taken = new VoiceWork[utteranceCount];
            var takenAt = new long[utteranceCount];
            Exception? workerFailure = null;
            var takenCount = 0;
            var extraWork = false;
            var worker = new Thread(() =>
            {
                try
                {
                    Park(host);
                    while (takenCount < utteranceCount && voice.TryTakeWork(out taken[takenCount], out _))
                        takenAt[takenCount++] = Stopwatch.GetTimestamp();
                    extraWork = voice.TryTakeWork(out _, out _);
                }
                catch (Exception exception) { workerFailure = exception; }
            }) { IsBackground = true };
            worker.Start();
            Worker(host) = worker;
            Assert.True(SpinWait.SpinUntil(() => (worker.ThreadState & ThreadState.WaitSleepJoin) != 0, TimeSpan.FromSeconds(10)),
                "The worker did not enter the idle wait.");

            long allocatedBytes = 0;
            lock (Gate(host))
            {
                for (var i = 0; i < utteranceCount; i++)
                {
                    submittedAt[i] = Stopwatch.GetTimestamp();
                    var before = GC.GetAllocatedBytesForCurrentThread();
                    var written = voice.WriteAudio(clips[i]);
                    var accepted = voice.TryEndUtterance(out submittedIds[i]);
                    allocatedBytes += GC.GetAllocatedBytesForCurrentThread() - before;
                    Assert.True(written);
                    Assert.True(accepted);
                }
            }

            Assert.True(worker.Join(TimeSpan.FromSeconds(20)), "The worker did not leave the idle wait.");
            Assert.Null(workerFailure);
            Assert.Equal(utteranceCount, wake.Pulses);
            Assert.Equal(utteranceCount, takenCount);
            Assert.False(extraWork);
            Assert.Equal(0L, allocatedBytes);
            var longestPickup = TimeSpan.Zero;
            for (var i = 0; i < takenCount; i++)
            {
                Assert.Equal((ulong)i + 1, submittedIds[i]);
                Assert.Equal(submittedIds[i], taken[i].Utterance);
                Assert.True(voice.SlotPcm(taken[i].Slot, taken[i].Length).SequenceEqual(clips[i]));
                voice.FreeSlot(taken[i].Slot);
                var pickup = Stopwatch.GetElapsedTime(submittedAt[i], takenAt[i]);
                if (pickup > longestPickup) longestPickup = pickup;
                output.WriteLine($"{utteranceCount}-utterance burst, ID {taken[i].Utterance}: {pickup.TotalMilliseconds:F3} ms to dequeue");
            }
            Assert.True(longestPickup < TimeSpan.FromSeconds(1), $"Idle worker took {longestPickup.TotalMilliseconds:F3} ms to dequeue published PCM.");
        }
        finally
        {
            host.Dispose();
            hostHandle.Free();
            hub.Free();
        }
    }
}
