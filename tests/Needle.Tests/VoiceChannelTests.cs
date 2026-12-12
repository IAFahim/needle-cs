using System;
using System.Runtime.CompilerServices;
using Xunit;

namespace Needle.Tests;

public sealed unsafe class VoiceChannelTests
{
    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "work")]
    private static extern ref RingOps.Header* Work(ref VoiceChannel channel);

    [Theory]
    [InlineData(1, 2)]
    [InlineData(2, 2)]
    [InlineData(3, 4)]
    [InlineData(8, 8)]
    public void WorkKeepsBothAudioSlotsAndRetriesTheWaitingClip(int requested, int cells)
    {
        var channel = VoiceChannel.Allocate(requested, 8);
        try
        {
            ReadOnlySpan<float> a = [0.125f, -0.25f], b = [-0.5f, 0.625f, 0.75f], retry = [0.875f];
            for (var pass = 0; pass < 4; pass++)
            {
                Assert.True(channel.WriteAudio(a));
                Assert.True(channel.TryEndUtterance(out var first));
                Assert.True(channel.WriteAudio(b));
                Assert.True(channel.TryEndUtterance(out var second));
                Assert.True(RingOps.HasItems<VoiceWork>(Work(ref channel)), "first voice work must remain readable after the second admission");
                Assert.Equal((long)cells, Work(ref channel)->Mask + 1);
                Assert.Equal(first + 1, second);

                Assert.True(channel.WriteAudio(retry));
                Assert.False(channel.TryEndUtterance(out var rejected));
                Assert.Equal(0UL, rejected);
                ReadWork(ref channel, first, a);
                ReadWork(ref channel, second, b);
                Assert.True(channel.TryEndUtterance(out var third));
                Assert.Equal(second + 1, third);
                ReadWork(ref channel, third, retry);
                Assert.False(RingOps.HasItems<VoiceWork>(Work(ref channel)));
            }
        }
        finally { channel.Free(); }
    }

    private static void ReadWork(ref VoiceChannel channel, ulong id, ReadOnlySpan<float> pcm)
    {
        Assert.True(RingOps.HasItems<VoiceWork>(Work(ref channel)));
        Assert.True(channel.TryTakeWork(out var work, out _));
        Assert.Equal(id, work.Utterance);
        Assert.True(channel.SlotPcm(work.Slot, work.Length).SequenceEqual(pcm));
        channel.FreeSlot(work.Slot);
    }

    [Theory]
    [InlineData(1, 2)]
    [InlineData(2, 2)]
    [InlineData(3, 4)]
    [InlineData(8, 8)]
    public void VoiceRepliesRefuseAFullQueueWithoutOverwriting(int requested, int cells)
    {
        var channel = VoiceChannel.Allocate(8, requested);
        try
        {
            for (var pass = 0; pass < 4; pass++)
            {
                var start = 1 + pass * cells;
                for (var i = start; i < start + cells; i++)
                {
                    var reply = new VoiceReply { Utterance = (ulong)i, Ticket = (ulong)i + 100, TranscriptLength = 1 };
                    reply.Transcript[0] = (byte)i;
                    Assert.True(channel.TryPublishReply(in reply));
                }
                Assert.True(channel.HasCompletedReply, "first voice reply must remain readable when the queue fills");
                Assert.False(channel.TryPublishReply(default));
                for (var i = start; i < start + cells; i++)
                {
                    Assert.True(channel.HasCompletedReply);
                    Assert.True(channel.TryReceive(out var reply));
                    Assert.Equal((ulong)i, reply.Utterance);
                    Assert.Equal((ulong)i + 100, reply.Ticket);
                    Assert.Equal(1, reply.TranscriptLength);
                    Assert.Equal((byte)i, reply.Transcript[0]);
                }
                Assert.False(channel.HasCompletedReply);
            }
        }
        finally { channel.Free(); }
    }

    [Theory]
    [InlineData(1, 2)]
    [InlineData(2, 2)]
    [InlineData(3, 4)]
    [InlineData(8, 8)]
    public void DirectRepliesRefuseAFullQueueWithoutOverwriting(int requested, int cells)
    {
        var channel = VoiceChannel.Allocate(8, requested);
        try
        {
            for (var pass = 0; pass < 4; pass++)
            {
                var start = 1 + pass * cells;
                for (var i = start; i < start + cells; i++)
                {
                    var reply = new ChannelReply { Ticket = (ulong)i };
                    reply.Response[0] = (byte)i;
                    Assert.True(channel.TryPublishDirect(in reply));
                }
                Assert.True(channel.HasDirectReply, "first direct reply must remain readable when the queue fills");
                Assert.False(channel.TryPublishDirect(default));
                for (var i = start; i < start + cells; i++)
                {
                    Assert.True(channel.HasDirectReply);
                    Assert.True(channel.TryReceiveDirect(out var reply));
                    Assert.Equal((ulong)i, reply.Ticket);
                    Assert.Equal((byte)i, reply.Response[0]);
                }
                Assert.False(channel.HasDirectReply);
            }
        }
        finally { channel.Free(); }
    }
}
