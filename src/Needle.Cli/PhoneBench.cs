using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using Needle;

namespace Needle.Cli;

internal static class PhoneBench
{
    static readonly string[] Queries =
    [
        "move to 120, 45",
        "attack the orc chieftain",
        "give Lyra 3 potions",
        "switch to wedge formation and follow the captain",
        "stop everything",
        "give 50 gold to Borin then move to 10, 20",
        "follow Mira",
        "form a circle",
    ];

    internal static void Inference(string modelPath, string toolsPath, string gameToolsPath, bool reverse)
    {
        Console.WriteLine($"PHONE tier={Tiers.Active}");
        var tools = File.ReadAllText(toolsPath);
        using (var model = Model.Open(modelPath))
        {
            foreach (var threads in reverse ? new[] { 4, 1 } : new[] { 1, 4 })
            {
                var profile = BenchProfile.Run(model, tools, "what's it like in Lagos right now?", threads, 5, 40);
                var median = profile.DecodeStage((int)Stage.Mlp).Median;
                if (!double.IsFinite(median) || profile.Reps.Count != 5) throw new InvalidOperationException("Invalid MLP profile");
                Console.WriteLine(FormattableString.Invariant($"PHONE mlp_t{threads}_us_per_token={median:F3} decode_tokens={profile.DecodeTokens}"));
            }
            foreach (var tokens in reverse ? new[] { 2, 1 } : new[] { 1, 2 })
            {
                var projection = BenchKernels.MeasureQProjection(model, tokens);
                Console.WriteLine(FormattableString.Invariant($"PHONE q_proj_t{tokens}_us={projection.Nanoseconds.Median / 1000:F3}"));
            }
        }
        GamePath(modelPath, File.ReadAllText(gameToolsPath));
    }

    static void GamePath(string model, string tools)
    {
        var encoded = Queries.Select(Encoding.UTF8.GetBytes).ToArray();
        var cost = new double[encoded.Length];
        var allocated = 0L;
        using var host = new NeedleHost();
        var channel = host.Start(new HostOptions
        {
            ModelPath = model,
            ToolsJson = tools,
            StatelessQueries = true,
            Session = new NeedleOptions { Threading = ThreadPolicy.Game.WithThreads(4) },
        });
        Ask(channel, encoded[0], out _, out _);
        for (var i = 0; i < encoded.Length; i++)
        {
            Ask(channel, encoded[i], out cost[i], out var bytes);
            allocated += bytes;
        }
        Console.WriteLine(FormattableString.Invariant($"PHONE game_main_us={Spread.Of(cost).Median:F3} asks={cost.Length} managed_bytes={allocated}"));
    }

    static void Ask(NeedleChannel channel, byte[] query, out double microseconds, out long allocated)
    {
        var before = GC.GetAllocatedBytesForCurrentThread();
        var start = Stopwatch.GetTimestamp();
        var submitted = channel.TrySubmitQuery(query, out var ticket);
        var submitTicks = Stopwatch.GetTimestamp() - start;
        allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        if (!submitted) throw new InvalidOperationException("Game request was refused by the channel");
        var deadline = start + 120 * Stopwatch.Frequency;
        while (Stopwatch.GetTimestamp() < deadline)
        {
            Thread.Sleep(1);
            before = GC.GetAllocatedBytesForCurrentThread();
            start = Stopwatch.GetTimestamp();
            var received = channel.TryReceive(out var reply);
            var pollTicks = Stopwatch.GetTimestamp() - start;
            allocated += GC.GetAllocatedBytesForCurrentThread() - before;
            if (!received) continue;
            if (reply.Ticket != ticket || reply.Reply.Status is ReplyStatus.Failed or ReplyStatus.Cancelled)
                throw new InvalidOperationException($"Game reply {reply.Ticket} was {reply.Reply.Status} for ticket {ticket}");
            microseconds = BenchTiming.Nanoseconds(submitTicks + pollTicks) / 1000.0;
            return;
        }
        throw new InvalidOperationException("Game request timed out");
    }

    internal static void Memory()
    {
        if (!File.Exists("/proc/self/status")) return;
        foreach (var line in File.ReadLines("/proc/self/status"))
            if (line.StartsWith("VmHWM:", StringComparison.Ordinal) || line.StartsWith("Cpus_allowed_list:", StringComparison.Ordinal))
                Console.WriteLine("PHONE " + line);
    }
}
