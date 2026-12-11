using System;
using System.Reflection;
using System.Text;
using System.Threading;
using Xunit;

namespace Needle.Tests;

public sealed class VoiceLedgerChannelTests
{
    const BindingFlags InstanceFields = BindingFlags.Instance | BindingFlags.NonPublic;

    static void Set(VoiceHost host, string name, object value) =>
        typeof(VoiceHost).GetField(name, InstanceFields)!.SetValue(host, value);

    static VoiceChannel WireHost(VoiceHost host, NeedleChannel hub, int capacity)
    {
        var voice = VoiceChannel.Allocate(2, 2);
        Set(host, "channel", voice);
        Set(host, "hubChannel", hub);
        Set(host, "pendingUtterance", new ulong[capacity]);
        Set(host, "pendingTicket", new ulong[capacity]);
        Set(host, "pendingText", new byte[capacity * 2048]);
        Set(host, "pendingLength", new int[capacity]);
        Set(host, "pendingTotal", new int[capacity]);
        return voice;
    }

    [Theory]
    [InlineData(64)]
    [InlineData(65)]
    public void RepliesRetainVoiceIdentityWhileOneHubRequestIsHeld(int total)
    {
        const int capacity = 64;
        Assert.Equal(capacity, NeedleChannel.DefaultCapacity);
        var host = new VoiceHost();
        var hub = NeedleChannel.Allocate(capacity, 2);
        try
        {
            var voice = WireHost(host, hub, capacity);
            var drain = typeof(VoiceHost).GetMethod("DrainReplies", InstanceFields)!.CreateDelegate<Action>(host);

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

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FullLedgerAdmissionStopsOrResumesAfterVoiceCredit(bool stop)
    {
        const int capacity = 64;
        const int timeout = 10_000;
        var host = new VoiceHost();
        var hub = NeedleChannel.Allocate(capacity, 2);
        Thread? worker = null, disposer = null;
        Exception? workerError = null, disposerError = null;
        ulong oldest = 0;
        var readyToReturnCredit = false;
        var returnedCredit = false;
        var disposed = false;

        Thread StartDisposal()
        {
            var thread = new Thread(() =>
            {
                try { host.Dispose(); }
                catch (Exception ex) { disposerError = ex; }
            }) { IsBackground = true };
            thread.Start();
            return thread;
        }

        try
        {
            var voice = WireHost(host, hub, capacity);
            Assert.True(hub.TrySubmitQuery("direct sentinel"u8, out var sentinel));
            Assert.True(hub.TryClaim(out _, out var claimedSentinel));
            Assert.Equal(sentinel, claimedSentinel);
            for (ulong id = 1; id <= capacity; id++)
            {
                Assert.True(host.TryAdmitTranscript(id, "held voice"u8));
                Assert.True(hub.TryClaim(out _, out var ticket));
                if (id == 1) oldest = ticket;
            }
            readyToReturnCredit = true;
            Assert.True(hub.TryPublishReply(new ChannelReply { Ticket = sentinel }));

            worker = new Thread(() =>
            {
                try { host.AdmitTranscript(capacity + 1, "next voice"u8); }
                catch (Exception ex) { workerError = ex; }
            }) { IsBackground = true };
            Set(host, "worker", worker);
            worker.Start();

            ChannelReply direct = default;
            Assert.True(SpinWait.SpinUntil(() => voice.TryReceiveDirect(out direct), timeout),
                "The admission worker did not drain the direct sentinel.");
            Assert.Equal(sentinel, direct.Ticket);
            Assert.False(hub.TryClaim(out _, out _));

            if (stop)
            {
                disposer = StartDisposal();
                Assert.True(disposer.Join(timeout), "Dispose did not join the admission worker while all voice credits were held.");
                Assert.False(worker.IsAlive);
                Assert.False(hub.TryClaim(out _, out _));
            }
            else
            {
                returnedCredit = hub.TryPublishReply(new ChannelReply { Ticket = oldest });
                Assert.True(returnedCredit);
                Assert.True(worker.Join(timeout), "Returning voice credit did not resume the admission worker.");
                Assert.True(voice.TryReceive(out var released));
                Assert.Equal(oldest, released.Ticket);
                Assert.Equal(1UL, released.Utterance);
                Assert.True(hub.TryClaim(out var request, out _));
                Assert.Equal(ChannelRequestKind.Query, request.Kind);
                Assert.Equal("next voice"u8.ToArray(), Utf8.AsSpan(ref request.Utf8, request.Utf8Length).ToArray());
                Assert.False(hub.TryClaim(out _, out _));
            }

            Assert.Null(workerError);
        }
        finally
        {
            if (worker?.IsAlive == true && readyToReturnCredit && !returnedCredit)
                hub.TryPublishReply(new ChannelReply { Ticket = oldest });
            disposer ??= StartDisposal();
            disposed = disposer.Join(timeout);
            if (disposed && worker?.IsAlive != true)
                hub.Free();
        }

        Assert.True(disposed, "Dispose did not finish after test cleanup.");
        Assert.Null(disposerError);
    }
}
