using System;
using System.Diagnostics;
using System.Threading;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

public class AgentPostTests
{
    readonly ITestOutputHelper output;

    public AgentPostTests(ITestOutputHelper output) => this.output = output;

    static NeedleAgent Open(NeedleModel model, int threads = 1) =>
        model.Agent(SessionCases.DefaultTools(), new AgentOptions { Threads = Assets.ThreadsFor(threads), AutoDate = Toggle.Off, Stateless = true });

    static bool Poll(NeedleAgent agent, out Answer answer)
    {
        var clock = Stopwatch.StartNew();
        while (clock.Elapsed < TimeSpan.FromMinutes(2))
        {
            if (agent.TryTake(out answer)) return true;
            Thread.Sleep(1);
        }
        answer = default;
        return false;
    }

    [Fact]
    public void PostedAnswersMatchAsking()
    {
        Assets.Require();
        using var model = NeedleModel.Open(Assets.Model);
        using var agent = Open(model);
        var direct = agent.Ask("set a timer for 12 minutes and play some Miles Davis");
        var expectedCount = direct.Calls.Count;
        var expectedFirst = direct.Calls[0].ToString();

        Assert.True(agent.TryPost("set a timer for 12 minutes and play some Miles Davis"));
        Assert.False(agent.TryPost("another request while busy"));
        Assert.True(Poll(agent, out var posted));
        Assert.Equal(expectedCount, posted.Calls.Count);
        Assert.Equal(expectedFirst, posted.Calls[0].ToString());
        Assert.False(agent.IsBusy);
        Assert.False(agent.TryTake(out _));
    }

    [Fact]
    public void AskingWhileBusyThrows()
    {
        Assets.Require();
        using var model = NeedleModel.Open(Assets.Model);
        using var agent = Open(model);
        agent.Post("set a timer for 12 minutes");
        if (agent.IsBusy) Assert.Throws<InvalidOperationException>(() => agent.Ask("hello"));
        var answer = agent.Take();
        Assert.True(answer.Ok, answer.ToString());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SupersedingCompletedPostCannotExposeStaleAnswerOrEvents(bool forget)
    {
        Assets.Require();
        using var model = NeedleModel.Open(Assets.Model);
        using var agent = Open(model);

        agent.Post("set a timer for 12 minutes");
        Assert.True(SpinWait.SpinUntil(() => !agent.IsBusy, TimeSpan.FromSeconds(30)));
        if (forget) agent.Forget();
        else
        {
            var direct = agent.Ask("what's it like in Lagos right now?");
            Assert.True(direct.Ok, direct.ToString());
            Assert.Equal(1, direct.Calls.Count);
            Assert.True(direct.Calls[0].Is("get_weather"));
        }

        var stalePoll = agent.TryPoll(out var events);
        var staleCount = events.Count;
        var eventCall = "-";
        if (!forget && stalePoll && events.TryGetEnd(out var final))
        {
            var answer = final.Answer;
            if (answer.Ok && answer.Calls.Count == 1) eventCall = answer.Calls[0].Name.ToString();
        }
        var staleTake = agent.TryTake(out var stale);
        var takenCall = "-";
        if (!forget && staleTake && stale.Ok && stale.Calls.Count == 1)
            takenCall = stale.Calls[0].Name.ToString();
        output.WriteLine($"forget={forget}: stale poll={stalePoll} ({staleCount} events), stale take={staleTake}, event call={eventCall}, taken call={takenCall}");

        // New posts still deliver their own exact result and final event.
        agent.Post("set a timer for 5 minutes");
        var next = agent.Take();
        Assert.True(next.Ok, next.ToString());
        Assert.Equal(1, next.Calls.Count);
        Assert.True(next.Calls[0].Is("set_timer"));
        Assert.True(next.Calls[0].TryGetInt32("minutes", out var minutes));
        Assert.Equal(5, minutes);
        Assert.True(agent.TryPoll(out var latest));
        Assert.True(latest.TryGetEnd(out var last));
        Assert.Equal(next.Calls[0].ToString(), last.Answer.Calls[0].ToString());
        Assert.False(agent.TryTake(out _));
        Assert.False(agent.TryPoll(out _));

        Assert.True(!staleTake && !stalePoll && staleCount == 0,
            $"A superseded post reappeared: stale take={staleTake}, stale events={staleCount}, event call={eventCall}, taken call={takenCall}");
    }

    [Fact]
    public void DisposingWhileRunningDoesNotHang()
    {
        Assets.Require();
        using var model = NeedleModel.Open(Assets.Model);
        var agent = Open(model);
        agent.Post("set a timer for 12 minutes and play some Miles Davis");
        var clock = Stopwatch.StartNew();
        agent.Dispose();
        Assert.True(clock.Elapsed < TimeSpan.FromSeconds(30));
        Assert.False(agent.IsOpen);
    }

    [Fact]
    public void PostingDoesNotAllocate()
    {
        Assets.Require();
        using var model = NeedleModel.Open(Assets.Model);
        using var agent = Open(model);
        for (var i = 0; i < 3; i++) { agent.Post("set a timer for 12 minutes"); agent.Take(); }
        var before = GC.GetAllocatedBytesForCurrentThread();
        for (var i = 0; i < 6; i++)
        {
            agent.Post("set a timer for 12 minutes");
            while (!agent.TryTake(out var answer)) Thread.SpinWait(64);
        }
        Assert.Equal(0, GC.GetAllocatedBytesForCurrentThread() - before);
    }

    [Fact]
    public void PostingCostsLittleOverAskingUnderLoad()
    {
        using var model = NeedleModel.Open(Assets.Model);
        using var agent = Open(model, 2);
        const string query = "set a timer for 12 minutes";
        var ask = agent.Ask(query);
        Assert.True(ask.Ok, ask.ToString());
        Assert.Equal(1, ask.Calls.Count);
        var expected = ask.Calls[0].ToString();
        agent.Post(query);
        Assert.True(Poll(agent, out var post));
        Assert.True(post.Ok, post.ToString());
        Assert.Equal(1, post.Calls.Count);
        Assert.Equal(expected, post.Calls[0].ToString());
        if (!LatencyGate.Enabled) return;

        var stop = 0;
        var hogs = new Thread[Environment.ProcessorCount];
        for (var i = 0; i < hogs.Length; i++)
        {
            hogs[i] = new Thread(() => { var x = 0L; while (Volatile.Read(ref stop) == 0) x++; }) { IsBackground = true, Priority = ThreadPriority.BelowNormal };
            hogs[i].Start();
        }
        try
        {
            var direct = new double[7];
            var posted = new double[7];
            for (var i = 0; i < direct.Length; i++)
            {
                var clock = Stopwatch.StartNew();
                agent.Ask(query);
                direct[i] = clock.Elapsed.TotalMilliseconds;
                clock.Restart();
                agent.Post(query);
                while (!agent.TryTake(out _)) Thread.Sleep(0);
                posted[i] = clock.Elapsed.TotalMilliseconds;
            }
            Array.Sort(direct);
            Array.Sort(posted);
            output.WriteLine($"under load ({hogs.Length} busy threads): ask median {direct[3]:0.0} ms, post+take median {posted[3]:0.0} ms");
            Assert.True(posted[3] <= direct[3] * 2 + 20, $"posting took {posted[3]:0.0} ms against {direct[3]:0.0} ms asking directly");
        }
        finally
        {
            Volatile.Write(ref stop, 1);
            foreach (var hog in hogs) hog.Join();
        }
    }
}
