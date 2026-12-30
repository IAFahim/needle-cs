using System;
using System.Buffers.Binary;
using System.Diagnostics;
using System.IO;
using System.Threading;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

public sealed unsafe class SharedChannelTests
{
    readonly ITestOutputHelper output;

    public SharedChannelTests(ITestOutputHelper output) => this.output = output;

    [Fact]
    public void TwoViewsOfOneMappingRoundTripRequestsAndReplies()
    {
        var path = SharedChannel.NewPath();
        try
        {
            using var server = SharedChannel.Create(path, 16, 16);
            using var client = SharedChannel.Open(path);
            Assert.True(server.Channel.IsShared);
            Assert.True(client.Channel.IsShared);
            output.WriteLine($"server base=0x{(ulong)server.Channel.Identity:X} client base=0x{(ulong)client.Channel.Identity:X}");

            Assert.True(client.Channel.TrySubmitQuery("shared hello"u8, out var ticket));
            Assert.True(SharedChannel.WaitForRequest(server.Channel, 5000));

            Assert.True(server.Channel.TryClaim(out var request, out var claimed));
            Assert.Equal(ticket, claimed);
            Assert.Equal(ChannelRequestKind.Query, request.Kind);
            Assert.True("shared hello"u8.SequenceEqual(Utf8.AsSpan(ref request.Utf8, request.Utf8Length)));

            ChannelReply reply = default;
            reply.Ticket = claimed;
            Assert.True(server.Channel.TryPublishReply(in reply));
            Assert.True(SharedChannel.WaitForReply(client.Channel, out var received, 5000));
            Assert.Equal(ticket, received.Ticket);
        }
        finally
        {
            DeleteQuiet(path);
        }
    }

    [Fact]
    public void SharedSubmitIgnoresStaleWakePointer()
    {
        var path = SharedChannel.NewPath();
        try
        {
            using var server = SharedChannel.Create(path, 4, 4);
            using var client = SharedChannel.Open(path);
            client.Channel.SetWake((delegate*<void*, void>)unchecked((nint)0xDEADBEEFu), (void*)0x1234);
            Assert.True(client.Channel.TrySubmitQuery("no wake"u8, out _));
            Assert.True(server.Channel.TryClaim(out _, out _));
        }
        finally
        {
            DeleteQuiet(path);
        }
    }

    [Fact]
    public void CancelPropagatesAcrossViews()
    {
        var path = SharedChannel.NewPath();
        try
        {
            using var server = SharedChannel.Create(path, 4, 4);
            using var client = SharedChannel.Open(path);
            Assert.True(client.Channel.TrySubmitQuery("cancel me"u8, out var ticket));
            client.Channel.Cancel(ticket);
            Assert.True(server.Channel.IsCancelled(ticket));
        }
        finally
        {
            DeleteQuiet(path);
        }
    }

    [Theory]
    [InlineData(true, 1L)]
    [InlineData(false, 3L)]
    public void AttachRejectsRingMaskThatDisagreesWithDeclaredCapacity(bool request, long mask)
    {
        var path = SharedChannel.NewPath();
        try
        {
            long offset;
            long original;
            using (var server = SharedChannel.Create(path, 4, 8))
            {
                var header = request ? server.Channel.requests : server.Channel.replies;
                original = header->Mask;
                Assert.Equal(request ? 3L : 7L, original);
                Assert.NotEqual(mask, original);
                offset = (byte*)&header->Mask - server.Channel.block;
            }

            using (var file = new FileStream(path, FileMode.Open, FileAccess.Write, FileShare.Read))
            {
                Assert.InRange(offset, 0L, file.Length - sizeof(long));
                file.Position = offset;
                file.Write(BitConverter.GetBytes(mask));
            }

            var error = Assert.Throws<InvalidDataException>(() =>
            {
                using var opened = SharedChannel.Open(path);
            });
            Assert.Contains("ring mask", error.Message);

            using (var file = new FileStream(path, FileMode.Open, FileAccess.Write, FileShare.Read))
            {
                file.Position = offset;
                file.Write(BitConverter.GetBytes(original));
            }
            using var restored = SharedChannel.Open(path);
            Assert.True(restored.Channel.IsShared);
        }
        finally { DeleteQuiet(path); }
    }

    [Fact]
    public void AttachRejectsVersionOneMappings()
    {
        var path = SharedChannel.NewPath();
        try
        {
            var oldHeader = new byte[48];
            BinaryPrimitives.WriteInt64LittleEndian(oldHeader.AsSpan(8), 1);
            BinaryPrimitives.WriteInt64LittleEndian(oldHeader.AsSpan(16), 64);
            BinaryPrimitives.WriteInt64LittleEndian(oldHeader.AsSpan(24), 64);
            BinaryPrimitives.WriteInt64LittleEndian(oldHeader.AsSpan(32), 2);
            "NDLCHN01"u8.CopyTo(oldHeader.AsSpan(40));
            File.WriteAllBytes(path, oldHeader);

            var error = Assert.Throws<InvalidDataException>(() => SharedChannel.Open(path));
            Assert.Contains("layout version 1 is incompatible with version 2", error.Message);
            Assert.Contains("Recreate the shared channel", error.Message);
        }
        finally
        {
            DeleteQuiet(path);
        }
    }

    [Fact]
    public void OpenMissingPathThrows()
    {
        Assert.Throws<FileNotFoundException>(() => SharedChannel.Open(SharedChannel.NewPath("needle-nope")));
    }

    [Fact]
    public void SharedPingPongTracksLocalChannelLatency()
    {
        var path = SharedChannel.NewPath();
        try
        {
            using var server = SharedChannel.Create(path, 64, 64);
            using var client = SharedChannel.Open(path);
            var elapsed = new long[512];
            if (!LatencyGate.Enabled)
            {
                MeasurePingPong(client.Channel, server.Channel, elapsed);
                return;
            }

            var local = NeedleChannel.Allocate(64, 64);
            try
            {
                var injectSlowdown = LatencyGate.InjectSlowdown;
                long sharedTicks = long.MaxValue, localTicks = long.MaxValue;
                for (var round = 0; round < 8; round++)
                {
                    var sharedFirst = round % 2 == 0;
                    var first = sharedFirst ? MeasurePingPong(client.Channel, server.Channel, elapsed, injectSlowdown) : MeasurePingPong(local, local, elapsed);
                    var second = sharedFirst ? MeasurePingPong(local, local, elapsed) : MeasurePingPong(client.Channel, server.Channel, elapsed, injectSlowdown);
                    sharedTicks = Math.Min(sharedTicks, sharedFirst ? first : second);
                    localTicks = Math.Min(localTicks, sharedFirst ? second : first);
                }

                var sharedUs = sharedTicks * 1_000_000.0 / Stopwatch.Frequency;
                var localUs = localTicks * 1_000_000.0 / Stopwatch.Frequency;
                var ratio = (double)sharedTicks / localTicks;
                output.WriteLine($"best median ping-pong: shared {sharedUs:F2}us, local {localUs:F2}us ({ratio:F2}x)");
                Assert.Null(LatencyGate.PingPongViolation(sharedUs, localUs));
            }
            finally
            {
                local.Free();
            }
        }
        finally
        {
            DeleteQuiet(path);
        }
    }

    static long MeasurePingPong(NeedleChannel client, NeedleChannel server, long[] elapsed, bool injectSlowdown = false)
    {
        var stop = 0;
        var serverError = null as Exception;
        var serverThread = new Thread(() =>
        {
            try
            {
                while (Volatile.Read(ref stop) == 0)
                {
                    if (!server.TryClaim(out _, out var ticket)) { Thread.Yield(); continue; }
                    ChannelReply reply = default;
                    reply.Ticket = ticket;
                    if (!server.TryPublishReply(in reply))
                        throw new InvalidOperationException("reply ring was full with one request in flight");
                }
            }
            catch (Exception e) { serverError = e; }
        }) { IsBackground = true };
        serverThread.Start();

        try
        {
            for (var i = -64; i < elapsed.Length; i++)
            {
                var start = Stopwatch.GetTimestamp();
                var submitted = client.TrySubmitQuery("ping"u8, out var ticket);
                var received = SharedChannel.WaitForReply(client, out var reply, 5000);
                var ticks = LatencyGate.Elapsed(start, injectSlowdown);
                Assert.True(submitted);
                Assert.True(received);
                Assert.Equal(ticket, reply.Ticket);
                if (i >= 0) elapsed[i] = ticks;
            }
        }
        finally
        {
            Volatile.Write(ref stop, 1);
            serverThread.Join();
        }
        Assert.Null(serverError);
        Array.Sort(elapsed);
        return elapsed[elapsed.Length / 2];
    }

    static void DeleteQuiet(string path)
    {
        try { File.Delete(path); } catch { }
    }
}
