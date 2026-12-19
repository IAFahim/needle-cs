using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using Xunit;

namespace Needle.Tests;

public sealed unsafe class PoolTests
{
    const int Slots = 128;
    const int AffinityWords = 16;
    const long IdleBudgetNanoseconds = 3_000_000;
    const int IdleAttempts = 5;

    [DllImport("libc", EntryPoint = "sched_getaffinity")]
    static extern int SchedGetAffinity(int thread, nuint bytes, ulong* mask);

    [DllImport("libc", EntryPoint = "getpriority")]
    static extern int GetPriority(int scope, uint thread);

    [DllImport("libc", EntryPoint = "gettid")]
    static extern int ThreadId();

    static void Increment(void* context, int index) => ((int*)context)[index] += 1;

    static void RecordThread(void* context, int index)
    {
        ((int*)context)[index] = Environment.CurrentManagedThreadId;
        Thread.SpinWait(2000);
    }

    static ulong[] CallerAffinity()
    {
        var words = new ulong[AffinityWords];
        fixed (ulong* mask = words) Assert.Equal(0, SchedGetAffinity(0, AffinityWords * sizeof(ulong), mask));
        return words;
    }

    static int CallerNice() => GetPriority(0, (uint)ThreadId());

    static long WorkerCpuNanoseconds(Pool pool)
    {
        var total = 0L;
        foreach (var id in pool.NativeWorkerIds)
            total += long.Parse(File.ReadAllText($"/proc/self/task/{id}/schedstat").Split(' ')[0]);
        return total;
    }

    static void WaitForWorkers(Pool pool)
    {
        var deadline = Environment.TickCount64 + 5000;
        while (Array.IndexOf(pool.NativeWorkerIds, 0) >= 0 && Environment.TickCount64 < deadline) Thread.Sleep(1);
    }

    static void Burst(Pool pool, int jobs)
    {
        var counts = stackalloc int[Slots];
        for (var i = 0; i < Slots; i++) counts[i] = 0;
        for (var job = 0; job < jobs; job++) pool.Run(&Increment, counts, 1 + job % 7);
    }

    [Fact]
    public void EveryTaskRunsExactlyOnceAcrossManyBackToBackJobs()
    {
        using var pool = new Pool(8);
        var counts = (int*)NativeMemory.AllocZeroed(Slots * sizeof(int));
        var expected = new int[Slots];
        var mismatches = 0;
        try
        {
            for (var job = 0; job < 50_000; job++)
            {
                var tasks = 1 + job % 97;
                pool.Run(&Increment, counts, tasks);
                for (var i = 0; i < tasks; i++) expected[i]++;
                for (var i = 0; i < Slots; i++) if (counts[i] != expected[i]) mismatches++;
            }
        }
        finally { NativeMemory.Free(counts); }
        Assert.Equal(0, mismatches);
    }

    [Fact]
    public void ZeroSpinBudgetStillRunsEveryTaskExactlyOnce()
    {
        using var pool = new Pool(ThreadPolicy.Default.WithThreads(4).WithSpinMicroseconds(0));
        var counts = (int*)NativeMemory.AllocZeroed(Slots * sizeof(int));
        var expected = new int[Slots];
        var mismatches = 0;
        try
        {
            for (var job = 0; job < 5_000; job++)
            {
                var tasks = 1 + job % 97;
                pool.Run(&Increment, counts, tasks);
                for (var i = 0; i < tasks; i++) expected[i]++;
                for (var i = 0; i < Slots; i++) if (counts[i] != expected[i]) mismatches++;
            }
        }
        finally { NativeMemory.Free(counts); }
        Assert.Equal(0, mismatches);
    }

    [Fact]
    public void ConstructingPoolsLeavesCallerAffinityAndPriorityUnchanged()
    {
        if (!OperatingSystem.IsLinux()) return;
        var affinity = CallerAffinity();
        var nice = CallerNice();
        var policies = new[]
        {
            ThreadPolicy.Default.WithThreads(4),
            ThreadPolicy.Game.WithThreads(4),
            ThreadPolicy.Default.WithThreads(4).WithPlacement(CorePlacement.EfficiencyCores),
            ThreadPolicy.Default.WithThreads(4).WithCpus(0),
            ThreadPolicy.Default.WithThreads(4).WithCaller(CallerRole.Waits).WithPriority(WorkerPriority.Lowest),
        };
        foreach (var policy in policies)
        {
            using var pool = new Pool(policy);
            WaitForWorkers(pool);
            Burst(pool, 200);
            Assert.Equal(affinity, CallerAffinity());
            Assert.Equal(nice, CallerNice());
        }
        using (new Pool(4)) Assert.Equal(affinity, CallerAffinity());
    }

    [Fact]
    public void ConstructingEngineLeavesCallerAffinityUnchanged()
    {
        if (!OperatingSystem.IsLinux()) return;
        Assets.Require();
        using var model = Model.Open(Assets.Model);
        var affinity = CallerAffinity();
        var nice = CallerNice();
        using (var engine = new Engine(model, 256, 64, 4))
        {
            engine.Feed(new[] { 1, 2, 3, 4 });
            Assert.Equal(affinity, CallerAffinity());
        }
        using (var engine = new Engine(model, ThreadPolicy.Game.WithThreads(4), 256, 64))
        {
            engine.Feed(new[] { 1, 2, 3, 4 });
            Assert.Equal(affinity, CallerAffinity());
        }
        Assert.Equal(nice, CallerNice());
    }

    static long IdleCpuNanoseconds(ThreadPolicy policy)
    {
        var quietest = long.MaxValue;
        for (var attempt = 0; attempt < IdleAttempts; attempt++)
        {
            using var pool = new Pool(policy);
            WaitForWorkers(pool);
            Burst(pool, 2_000);
            var before = WorkerCpuNanoseconds(pool);
            Thread.Sleep(100);
            quietest = Math.Min(quietest, WorkerCpuNanoseconds(pool) - before);
        }
        return quietest;
    }

    static bool HasSchedulerStatistics() => OperatingSystem.IsLinux() && File.Exists($"/proc/self/task/{ThreadId()}/schedstat");

    [Fact]
    public void DefaultWorkersStopConsumingCpuWithinTheSpinBudget()
    {
        if (!HasSchedulerStatistics()) return;
        var consumed = IdleCpuNanoseconds(ThreadPolicy.Default.WithThreads(4));
        Assert.True(consumed < IdleBudgetNanoseconds, $"workers burned {consumed / 1000} us over 100 ms of idle");
    }

    [Fact]
    public void GameWorkersBurnUnderOneMillisecondAfterABurst()
    {
        if (!HasSchedulerStatistics()) return;
        var consumed = IdleCpuNanoseconds(ThreadPolicy.Game.WithThreads(4));
        Assert.True(consumed < 1_000_000, $"workers burned {consumed / 1000} us over 100 ms of idle");
    }

    [Fact]
    public void ParkedWorkersWakeForTheNextJob()
    {
        using var pool = new Pool(ThreadPolicy.Default.WithThreads(4).WithSpinMicroseconds(10));
        var counts = (int*)NativeMemory.AllocZeroed(Slots * sizeof(int));
        try
        {
            for (var round = 1; round <= 20; round++)
            {
                Thread.Sleep(5);
                pool.Run(&Increment, counts, 64);
                for (var i = 0; i < 64; i++) Assert.Equal(round, counts[i]);
            }
        }
        finally { NativeMemory.Free(counts); }
    }

    [Fact]
    public void PausedPoolRunsEverythingOnTheCallerAndStaysIdle()
    {
        using var pool = new Pool(ThreadPolicy.Default.WithThreads(4));
        var ids = (int*)NativeMemory.AllocZeroed(Slots * sizeof(int));
        try
        {
            WaitForWorkers(pool);
            pool.Pause();
            Assert.True(pool.IsPaused);
            pool.Run(&RecordThread, ids, 64);
            var caller = Environment.CurrentManagedThreadId;
            for (var i = 0; i < 64; i++) Assert.Equal(caller, ids[i]);
            pool.Resume();
            Assert.False(pool.IsPaused);
            var sawWorker = false;
            for (var attempt = 0; attempt < 200 && !sawWorker; attempt++)
            {
                pool.Run(&RecordThread, ids, 64);
                for (var i = 0; i < 64; i++) sawWorker |= ids[i] != caller;
            }
            Assert.True(sawWorker);
        }
        finally { NativeMemory.Free(ids); }
    }

    [Fact]
    public void PausedWorkersConsumeNoCpu()
    {
        if (!HasSchedulerStatistics()) return;
        using var pool = new Pool(ThreadPolicy.Default.WithThreads(4).WithSpinMicroseconds(5_000));
        WaitForWorkers(pool);
        Burst(pool, 500);
        pool.Pause();
        Thread.Sleep(20);
        var before = WorkerCpuNanoseconds(pool);
        Burst(pool, 500);
        Thread.Sleep(50);
        Assert.True(WorkerCpuNanoseconds(pool) - before < IdleBudgetNanoseconds);
        pool.Resume();
        Burst(pool, 500);
    }

    [Fact]
    public void WaitingCallerNeverRunsTasks()
    {
        using var pool = new Pool(ThreadPolicy.Default.WithThreads(3).WithCaller(CallerRole.Waits));
        var ids = (int*)NativeMemory.AllocZeroed(Slots * sizeof(int));
        try
        {
            var caller = Environment.CurrentManagedThreadId;
            foreach (var tasks in new[] { 1, 2, 17, 64 })
            {
                pool.Run(&RecordThread, ids, tasks);
                for (var i = 0; i < tasks; i++) Assert.NotEqual(caller, ids[i]);
                for (var i = 0; i < tasks; i++) Assert.NotEqual(0, ids[i]);
            }
        }
        finally { NativeMemory.Free(ids); }
    }

    [Fact]
    public void PolicyIsTotalAndResolvesWorkerCounts()
    {
        Assert.Equal(1, default(ThreadPolicy).Threads);
        Assert.Equal(0, default(ThreadPolicy).Workers);
        Assert.Equal(3, ThreadPolicy.Default.WithThreads(4).Workers);
        Assert.Equal(4, ThreadPolicy.Default.WithThreads(4).WithCaller(CallerRole.Waits).Workers);
        Assert.Equal(ThreadPolicy.AutoThreads, ThreadPolicy.Default.WithThreads(-5).Threads);
        Assert.Equal(0, ThreadPolicy.Default.WithSpinMicroseconds(-1).SpinMicroseconds);
        Assert.Equal(ThreadPolicy.DefaultSpinMicroseconds, ThreadPolicy.Default.SpinMicroseconds);
        Assert.Equal(CorePlacement.Any, new ThreadPolicy(2, 50, WorkerPriority.Normal, CorePlacement.Explicit, CallerRole.Participates, 0).Placement);
        Assert.Equal(0b101UL, ThreadPolicy.Default.WithCpus(0, 2, 99, -1).ExplicitCpus);
    }

    [Fact]
    public void TopologyParsesCpuListsAndSplitsHybridCores()
    {
        Assert.Equal(new[] { 0, 1, 2, 5 }, Topology.ParseList("0-2,5\n"));
        Assert.Empty(Topology.ParseList("\n"));
        Assert.Equal(0u, Topology.PerformanceFloor(new uint[] { 4000, 4000, 4100 }));
        Assert.Equal(5400u, Topology.PerformanceFloor(new uint[] { 3800, 3800, 5400, 5400 }));
        Assert.Equal(800u, Topology.PerformanceFloor(new uint[] { 400, 800, 1024 }));
    }

    [Fact]
    public void WindowsPlacementPrefersTheHigherSchedulingClassWithinAnEfficiencyClass()
    {
        const int record = 32;
        var buffer = new byte[12 * record];
        for (var lp = 0; lp < 12; lp++)
        {
            var at = lp * record;
            BitConverter.GetBytes(record).CopyTo(buffer, at);
            BitConverter.GetBytes(256 + lp).CopyTo(buffer, at + 8);
            buffer[at + 14] = (byte)lp;
            buffer[at + 15] = (byte)(lp & ~1);
            buffer[at + 20] = (byte)(lp / 2 is 0 or 4 ? 1 : 0);
        }
        var cores = Topology.ParseWindowsCpuSets(buffer);
        Assert.Equal(new[] { 256, 264, 258, 260 }, Topology.Best(cores, onlyPerformance: true, 4, allowed: null));
        Assert.Equal(6, Array.FindAll(cores, c => c.Performance && c.SmtRank == 0).Length);
    }

    [Fact]
    public void SpinBudgetsStayAtTheirMeasuredDefaults()
    {
        Assert.Equal(300, ThreadPolicy.DefaultSpinMicroseconds);
        Assert.Equal(50, ThreadPolicy.GameSpinMicroseconds);
        Assert.Equal(ThreadPolicy.DefaultSpinMicroseconds, ThreadPolicy.Default.SpinMicroseconds);
        Assert.Equal(ThreadPolicy.GameSpinMicroseconds, ThreadPolicy.Game.SpinMicroseconds);
    }

    [Fact]
    public void FrameBudgetsDefaultToUnlimitedAndClampNegativeInputs()
    {
        Assert.True(default(FrameBudget).IsUnlimited);
        Assert.True(FrameBudget.Unlimited.IsUnlimited);
        Assert.True(new NeedleOptions().FrameBudget.IsUnlimited);
        Assert.True(new FrameBudget(-3, -1.5).IsUnlimited);
        var tokens = FrameBudget.FromTokens(8);
        Assert.Equal(8, tokens.MaxTokensPerSlice);
        Assert.Equal(0, tokens.MaxMillisecondsPerSlice);
        Assert.False(tokens.IsUnlimited);
        var both = FrameBudget.FromMilliseconds(2.5).WithMaxTokensPerSlice(8);
        Assert.Equal(8, both.MaxTokensPerSlice);
        Assert.Equal(2.5, both.MaxMillisecondsPerSlice);
        Assert.False(both.IsUnlimited);
        Assert.True(both.WithMaxTokensPerSlice(0).WithMaxMillisecondsPerSlice(0).IsUnlimited);
    }
}

public sealed unsafe class TeamBarrierTests
{
    const int Phases = 4;

    struct TeamContext
    {
        public int* Seen;
        public TeamBarrier* Barrier;
        public int Members;
    }

    static void WriteSlots(void* context, int member)
    {
        var state = (TeamContext*)context;
        for (var phase = 0; phase < Phases; phase++)
        {
            state->Seen[member * Phases + phase] = phase + 1;
            Pool.Barrier(state->Barrier);
        }
    }

    static void CountMember(void* context, int member) => Interlocked.Increment(ref ((TeamContext*)context)->Seen[member]);

    static void RecordMember(void* context, int member) => ((int*)context)[member] = Environment.CurrentManagedThreadId;

    [Fact]
    public void TeamDispatchRendezvousEveryMemberAtEveryBarrier()
    {
        using var pool = new Pool(4);
        var members = pool.Members;
        Assert.Equal(4, members);
        var seen = stackalloc int[members * Phases];
        var barrier = stackalloc TeamBarrier[1];
        for (var round = 0; round < 50; round++)
        {
            for (var i = 0; i < members * Phases; i++) seen[i] = 0;
            var context = new TeamContext { Seen = seen, Barrier = barrier, Members = members };
            pool.RunTeam(&WriteSlots, &context, barrier, members);
            for (var i = 0; i < members * Phases; i++) Assert.True(seen[i] == (i % Phases) + 1, $"round {round} slot {i}");
        }
    }

    [Fact]
    public void TeamDispatchRunsEachMemberExactlyOnce()
    {
        using var pool = new Pool(4);
        var members = pool.Members;
        var counts = stackalloc int[members];
        var barrier = stackalloc TeamBarrier[1];
        for (var round = 0; round < 20; round++)
        {
            for (var i = 0; i < members; i++) counts[i] = 0;
            var context = new TeamContext { Seen = counts, Barrier = barrier, Members = members };
            pool.RunTeam(&CountMember, &context, barrier, members);
            for (var i = 0; i < members; i++) Assert.True(counts[i] == 1, $"round {round} member {i} ran {counts[i]} times");
        }
    }

    [Fact]
    public void TeamDispatchRendezvousWithWaitingCaller()
    {
        using var pool = new Pool(ThreadPolicy.Default.WithThreads(4).WithCaller(CallerRole.Waits));
        var members = pool.Members;
        var seen = stackalloc int[members * Phases];
        var barrier = stackalloc TeamBarrier[1];
        for (var round = 0; round < 20; round++)
        {
            for (var i = 0; i < members * Phases; i++) seen[i] = 0;
            var context = new TeamContext { Seen = seen, Barrier = barrier, Members = members };
            pool.RunTeam(&WriteSlots, &context, barrier, members);
            for (var i = 0; i < members * Phases; i++) Assert.True(seen[i] == (i % Phases) + 1, $"round {round} slot {i}");
        }
    }

    [Fact]
    public void PausedTeamRunsAsOneMemberOnTheCaller()
    {
        using var pool = new Pool(4);
        pool.Pause();
        var members = pool.Members;
        Assert.Equal(1, pool.TeamSize);
        var ids = stackalloc int[members];
        for (var i = 0; i < members; i++) ids[i] = 0;
        var barrier = stackalloc TeamBarrier[1];
        pool.RunTeam(&RecordMember, ids, barrier, pool.TeamSize);
        Assert.Equal(Environment.CurrentManagedThreadId, ids[0]);
        for (var i = 1; i < members; i++) Assert.Equal(0, ids[i]);
        pool.Resume();
    }

    [Fact]
    public void SingleThreadTeamRunsInlineWithoutWorkers()
    {
        using var pool = new Pool(1);
        Assert.Equal(1, pool.Members);
        var ran = 0;
        var barrier = stackalloc TeamBarrier[1];
        pool.RunTeam(&RecordMember, &ran, barrier, pool.Members);
        Assert.Equal(Environment.CurrentManagedThreadId, ran);
    }
    [Theory]
    [InlineData(CallerRole.Participates)]
    [InlineData(CallerRole.Waits)]
    public void LateExcludedWorkerWaitsForItsOwnInvitation(CallerRole caller)
    {
        const int late = 2;
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var policy = ThreadPolicy.Default.WithThreads(4).WithCaller(caller).WithSpinMicroseconds(0);
        using var pool = new Pool(policy, false, worker =>
        {
            if (worker != late) return;
            entered.Set();
            release.Wait();
        });
        var old = stackalloc int[4];
        var next = stackalloc int[4];
        new Span<int>(old, 4).Clear();
        new Span<int>(next, 4).Clear();
        TeamBarrier barrier = default;
        var first = new TeamContext { Seen = old };
        var second = new TeamContext { Seen = next };
        var premature = -1;
        try
        {
            Assert.True(entered.Wait(TimeSpan.FromSeconds(10)));
            pool.RunTeam(&CountMember, &first, &barrier, 2);
            pool.RunTeam(&CountMember, &second, &barrier, 4, false, () =>
            {
                release.Set();
                for (var i = 0; i < 2; i++)
                {
                    var previous = pool.WorkerPong(late);
                    Assert.True(SpinWait.SpinUntil(() => Stopwatch.GetTimestamp() > previous, 10_000));
                    pool.ProposeProbe(4);
                    var ping = pool.PingAt;
                    Assert.True(SpinWait.SpinUntil(() => pool.WorkerPong(late) >= ping, 10_000));
                }
                premature = Volatile.Read(ref next[late]);
            });
        }
        finally
        {
            release.Set();
            pool.Dispose();
        }
        Assert.Equal(0, premature);
        Assert.Equal(new[] { 1, 1, 0, 0 }, new ReadOnlySpan<int>(old, 4).ToArray());
        Assert.Equal(new[] { 1, 1, 1, 1 }, new ReadOnlySpan<int>(next, 4).ToArray());
    }

    [Theory]
    [InlineData(CallerRole.Participates, 0)]
    [InlineData(CallerRole.Participates, 100)]
    [InlineData(CallerRole.Waits, 0)]
    [InlineData(CallerRole.Waits, 100)]
    public void AlternatingTeamsFinishExactlyTheirMembers(CallerRole caller, int spinMicros)
    {
        const int rounds = 4096;
        ReadOnlySpan<int> sizes = [2, 4, 2, 3, 1, 3, 4, 2];
        var counts = new int[rounds * 4];
        var policy = ThreadPolicy.Default.WithThreads(4).WithCaller(caller).WithSpinMicroseconds(spinMicros);
        fixed (int* rows = counts)
        {
            using var pool = new Pool(policy, false);
            TeamBarrier barrier = default;
            for (var round = 0; round < rounds; round++)
            {
                var row = new TeamContext { Seen = rows + 4 * round };
                var size = sizes[round % sizes.Length];
                pool.RunTeam(&CountMember, &row, &barrier, size);
                for (var member = 0; member < 4; member++)
                    Assert.Equal(member < size ? 1 : 0, Volatile.Read(ref row.Seen[member]));
            }
        }
        for (var i = 0; i < counts.Length; i++)
            Assert.Equal(i % 4 < sizes[(i / 4) % sizes.Length] ? 1 : 0, counts[i]);
    }

    [Fact]
    public void AdaptiveTeamRunsOnlyTheRequestedMembers()
    {
        using var pool = new Pool(4);
        var counts = stackalloc int[pool.Members];
        var seen = stackalloc int[pool.Members * Phases];
        var barrier = stackalloc TeamBarrier[1];
        foreach (var size in new[] { 1, 2, 3, 4, 2, 4, 1 })
        {
            for (var i = 0; i < pool.Members; i++) counts[i] = 0;
            var context = new TeamContext { Seen = counts, Barrier = barrier, Members = size };
            pool.RunAdaptiveTeam(&CountMember, &context, barrier, size);
            for (var i = 0; i < pool.Members; i++) Assert.True(counts[i] == (i < size ? 1 : 0), $"size {size} member {i} ran {counts[i]} times");
            for (var i = 0; i < pool.Members * Phases; i++) seen[i] = 0;
            context = new TeamContext { Seen = seen, Barrier = barrier, Members = size };
            pool.RunAdaptiveTeam(&WriteSlots, &context, barrier, size);
            for (var i = 0; i < pool.Members * Phases; i++)
                Assert.True(seen[i] == (i / Phases < size ? i % Phases + 1 : 0), $"size {size} slot {i}");
        }
    }

    [Fact]
    public void PinnedTeamSizeIsReportedAndClampedToMembers()
    {
        using var pool = new Pool(ThreadPolicy.Default.WithThreads(4), sampleSystemIdle: false);
        Assert.Equal(4, pool.TeamMembers);
        pool.PinTeamMembers(2);
        Assert.Equal(2, pool.TeamMembers);
        pool.PinTeamMembers(9);
        Assert.Equal(4, pool.TeamMembers);
        pool.PinTeamMembers(0);
        Assert.Equal(4, pool.TeamMembers);
        pool.Pause();
        Assert.Equal(1, pool.TeamMembers);
        pool.Resume();
    }

    [Fact]
    public void TaskRunsUseOnlyTheSettledTeam()
    {
        using var pool = new Pool(ThreadPolicy.Default.WithThreads(4));
        var threads = stackalloc int[64];
        var caller = Environment.CurrentManagedThreadId;
        foreach (var (pinned, most) in new[] { (1, 1), (2, 2), (0, 4) })
        {
            pool.PinTeamMembers(pinned);
            for (var round = 0; round < 20; round++)
            {
                pool.Run(&RecordThread, threads, 64);
                var distinct = 0;
                for (var i = 0; i < 64; i++)
                {
                    Assert.NotEqual(0, threads[i]);
                    var seen = false;
                    for (var j = 0; j < i; j++) seen |= threads[j] == threads[i];
                    if (!seen) distinct++;
                }
                Assert.True(distinct <= most, $"pinned {pinned}: {distinct} threads ran tasks");
                if (pinned == 1) Assert.Equal(caller, threads[0]);
            }
        }
        pool.PinTeamMembers(0);
    }

    static void RecordThread(void* context, int task)
    {
        Thread.SpinWait(200);
        ((int*)context)[task] = Environment.CurrentManagedThreadId;
    }

    [Fact]
    public void IdleAndThreadCpuTimesAreReportedWhereTheOsSaysThem()
    {
        if (!OperatingSystem.IsLinux() && !OperatingSystem.IsWindows()) return;
        Assert.True(OsThreads.TrySystemIdleSeconds(out var first));
        Thread.Sleep(200);
        Assert.True(OsThreads.TrySystemIdleSeconds(out var second));
        Assert.True(second >= first, $"{first} then {second}");
        Assert.True(OsThreads.TryCurrentThreadCpu(out var before));
        var spentCpu = 0L;
        var giveUpAt = System.Diagnostics.Stopwatch.GetTimestamp() + System.Diagnostics.Stopwatch.Frequency * 5;
        while (spentCpu < 200_000 && System.Diagnostics.Stopwatch.GetTimestamp() < giveUpAt)
        {
            Thread.SpinWait(64);
            Assert.True(OsThreads.TryCurrentThreadCpu(out var now));
            spentCpu = now - before;
        }
        Assert.True(spentCpu >= 200_000, $"spinning for up to 5 s reported only {spentCpu / 10_000.0} ms of thread CPU");
    }

    [Fact]
    public void AdaptiveTeamFollowsTheCheapestSize()
    {
        var policy = ThreadPolicy.Default.WithThreads(4).WithPlacement(CorePlacement.Any);
        using var pool = new Pool(policy, sampleSystemIdle: false);
        var timestamp = Stopwatch.Frequency;
        AssertSettlesAt(pool, 1, [0, 16, 24, 0, 20], ref timestamp);
        AssertSettlesAt(pool, 4, [0, 16, 8, 0, 4], ref timestamp);
    }

    static void AssertSettlesAt(Pool pool, int expected, ReadOnlySpan<int> millisecondsBySize, ref long timestamp)
    {
        Span<long> pongs = stackalloc long[3];
        for (var run = 0; run < 128; run++)
        {
            var members = pool.TeamMembers;
            var ticks = millisecondsBySize[members] * Stopwatch.Frequency / 1_000;
            timestamp += Stopwatch.Frequency / 1_000;
            pongs.Fill(timestamp);
            pool.RecordAdaptiveTeamCost(members, ticks, timestamp, pongs);
        }
        Assert.Equal(expected, pool.SettledTeamMembers);
    }

    [Theory]
    [InlineData(24, 2)]
    [InlineData(26, 4)]
    public void AdaptiveTeamRequiresATimelyWorkerPong(int pongMilliseconds, int nextMembers)
    {
        var expired = pongMilliseconds > 25;
        var policy = ThreadPolicy.Default.WithThreads(4).WithPlacement(CorePlacement.Any);
        using var pool = new Pool(policy, sampleSystemIdle: false);
        var millisecond = Stopwatch.Frequency / 1_000;
        var cost = 20 * millisecond;
        var sentAt = Stopwatch.Frequency;
        Span<long> pongs = stackalloc long[3];
        pongs.Fill(sentAt - 16 * millisecond);
        for (var run = 15; run >= 0; run--)
            pool.RecordAdaptiveTeamCost(4, cost, sentAt - run * millisecond, pongs);

        Assert.Equal(4, pool.TeamMembers);
        pool.RecordAdaptiveTeamCost(4, cost, sentAt + millisecond, pongs);
        Assert.Equal(4, pool.TeamMembers);

        Assert.NotEqual(0, pool.PingAt);
        var probeEveryBefore = pool.ProbeEvery;
        var pongAt = sentAt + pongMilliseconds * millisecond;
        pongs[0] = pongAt;
        pool.RecordAdaptiveTeamCost(4, cost, pongAt, pongs);
        Assert.Equal(nextMembers, pool.TeamMembers);
        Assert.Equal(4, pool.SettledTeamMembers);
        Assert.Equal(0, pool.PingAt);
        Assert.Equal(expired ? Math.Min(probeEveryBefore * 2, 1024) : probeEveryBefore, pool.ProbeEvery);
    }

    [Fact]
    public void RealWorkersAnswerAPingWithAFreshPong()
    {
        var policy = ThreadPolicy.Default.WithThreads(4).WithPlacement(CorePlacement.Any);
        using var pool = new Pool(policy, sampleSystemIdle: false);
        Assert.True(pool.WorkerCount > 0);
        pool.ProposeProbe(4);
        var pingAt = pool.PingAt;
        Assert.NotEqual(0, pingAt);
        for (var worker = 0; worker < pool.WorkerCount; worker++)
        {
            var answered = SpinWait.SpinUntil(() => pool.WorkerPong(worker) >= pingAt, 30_000);
            Assert.True(answered, $"worker {worker} never answered the ping");
        }
    }
}
