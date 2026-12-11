using System;
using System.Reflection;
using System.Text;
using Xunit;

namespace Needle.Tests;

public sealed class VoiceLedgerChannelTests
{
    [Theory]
    [InlineData(64)]
    [InlineData(65)]
    public void RepliesRetainVoiceIdentityWhileOneHubRequestIsHeld(int total)
    {
        const int capacity = 64;
        Assert.Equal(capacity, NeedleChannel.DefaultCapacity);
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic;
        var host = new VoiceHost();
        var hub = NeedleChannel.Allocate(capacity, 2);
        try
        {
            var voice = VoiceChannel.Allocate(2, 2);
            void Set(string name, object value) => typeof(VoiceHost).GetField(name, flags)!.SetValue(host, value);
            Set("channel", voice);
            Set("hubChannel", hub);
            Set("pendingUtterance", new ulong[capacity]);
            Set("pendingTicket", new ulong[capacity]);
            Set("pendingText", new byte[capacity * 2048]);
            Set("pendingLength", new int[capacity]);
            Set("pendingTotal", new int[capacity]);
            var drain = typeof(VoiceHost).GetMethod("DrainReplies", flags)!.CreateDelegate<Action>(host);

            static byte[] Text(int index) => Encoding.UTF8.GetBytes($"move {index:D2} café");
            static ulong Utterance(int index) => (1UL << 40) + (ulong)index;
            ulong Claim(int index)
            {
                Assert.True(hub.TryClaim(out var request, out var ticket));
                Assert.Equal(ChannelRequestKind.Query, request.Kind);
                Assert.Equal(Text(index), Utf8.AsSpan(ref request.Utf8, request.Utf8Length).ToArray());
                return ticket;
            }
            void CheckReply(int index, ulong ticket)
            {
                var hasVoice = voice.TryReceive(out var reply);
                var hasDirect = voice.TryReceiveDirect(out var direct);
                Assert.True(hasVoice, $"No voice reply for request {index}, ticket {ticket}; direct ticket: {(hasDirect ? direct.Ticket : 0)}.");
                Assert.False(hasDirect);
                Assert.Equal(Utterance(index), reply.Utterance);
                Assert.Equal(ticket, reply.Ticket);
                Assert.Equal(Text(index), Utf8.AsSpan(ref reply.Transcript, reply.TranscriptLength).ToArray());
                Assert.False(reply.TranscriptTruncated);
                Assert.False(reply.QueryTruncated);
                Assert.False(voice.TryReceive(out _));
            }

            void Deliver(int index, ulong ticket)
            {
                Assert.True(hub.TryPublishReply(new ChannelReply { Ticket = ticket }));
                drain();
                CheckReply(index, ticket);
            }

            Assert.True(host.TryAdmitTranscript(Utterance(1), Text(1)));
            var held = Claim(1);
            for (var index = 2; index <= capacity; ++index)
                Assert.True(host.TryAdmitTranscript(Utterance(index), Text(index)));
            var acceptedWithoutCredit = total > capacity && host.TryAdmitTranscript(Utterance(total), Text(total));
            if (total > capacity && !acceptedWithoutCredit)
            {
                Assert.True(hub.TryPublishReply(new ChannelReply { Ticket = held }));
                Assert.False(host.TryAdmitTranscript(Utterance(total), Text(total)));
                CheckReply(1, held);
                Assert.True(host.TryAdmitTranscript(Utterance(total), Text(total)));
            }
            else
                Deliver(1, held);
            for (var index = 2; index <= total; ++index)
                Deliver(index, Claim(index));
            Assert.False(acceptedWithoutCredit);
            Assert.False(hub.TryClaim(out _, out _));

            Assert.True(hub.TrySubmitQuery("text-only"u8, out var directTicket));
            Assert.True(hub.TryClaim(out _, out var claimedDirect));
            Assert.Equal(directTicket, claimedDirect);
            Assert.True(hub.TryPublishReply(new ChannelReply { Ticket = claimedDirect }));
            drain();
            Assert.False(voice.TryReceive(out _));
            Assert.True(voice.TryReceiveDirect(out var directReply));
            Assert.Equal(directTicket, directReply.Ticket);
            Assert.False(voice.TryReceiveDirect(out _));
        }
        finally
        {
            host.Dispose();
            hub.Free();
        }
    }
}
