using Xunit;
using System;
using System.Threading;
using System.Threading.Tasks;
using Needle;

namespace Needle.Tests;

internal static class InferenceThreadSelfDisposeProbe
{
    internal readonly record struct Observation(
        bool Returned, bool WorkerWaiting, bool AcceptedJobWaiting,
        bool RejectsNewWork, bool AcceptedJobCompleted, bool WorkerStopped,
        bool InterruptedDuringCleanup, string? SelfError);

    internal static bool Waiting(Thread? worker) =>
        worker != null && worker.IsAlive && (worker.ThreadState & ThreadState.WaitSleepJoin) != 0;

    internal static bool RejectNewWork(InferenceThread owner, out Task<int>? unexpected)
    {
        unexpected = null;
        try { unexpected = owner.Run(() => 43); return false; }
        catch (ObjectDisposedException) { return true; }
    }

    internal static bool ConfirmedOwnJoin(Thread? worker, Task<int>? own, int atDispose, bool closed) =>
        closed && atDispose != 0 && own != null && !own.IsCompleted && Waiting(worker);

    internal static bool BoundedExternalDispose(InferenceThread owner, Thread? worker, TimeSpan limit)
    {
        Exception? closeError = null;
        var closer = new Thread(() =>
        {
            try { owner.Dispose(); } catch (Exception e) { closeError = e; }
        }) { IsBackground = true };
        closer.Start();
        return closer.Join(limit) && closeError == null && (worker == null || !worker.IsAlive);
    }

    internal static Observation OwnCallbackDisposes()
    {
        var owner = new InferenceThread("needle-self-dispose-regression");
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        int atDispose = 0;
        Thread? worker = null;
        Task<int>? self = null;
        Task<int>? accepted = null;
        Task<int>? unexpected = null;
        bool interrupted = false;
        bool returned = false, blocked = false, pending = false, reject = false;
        bool drained = false, stopped = false;
        string? error = null;
        var limit = TimeSpan.FromSeconds(30);
        try
        {
            self = owner.Run(() =>
            {
                worker = Thread.CurrentThread;
                entered.Set();
                if (!release.Wait(limit)) throw new InvalidOperationException("fixture release missing");
                Volatile.Write(ref atDispose, 1);
                owner.Dispose();
                return 41;
            });
            if (!entered.Wait(limit)) throw new InvalidOperationException("fixture worker never entered");
            accepted = owner.Run(() => 42);
            release.Set();
            if (!SpinWait.SpinUntil(() => Volatile.Read(ref atDispose) != 0, limit))
                throw new InvalidOperationException("fixture never reached Dispose");
            if (!SpinWait.SpinUntil(() => self.IsCompleted || Waiting(worker), limit))
                throw new InvalidOperationException("fixture neither observed completion nor blocking join");
            reject = RejectNewWork(owner, out unexpected);
            Thread.Yield();
            blocked = ConfirmedOwnJoin(worker, self, Volatile.Read(ref atDispose), reject);
            returned = self.Status == TaskStatus.RanToCompletion && self.Result == 41;
            pending = !accepted.IsCompleted;
            if (blocked)
            {
                worker!.Interrupt();
                interrupted = true;
            }
            if (!SpinWait.SpinUntil(() => self.IsCompleted && accepted.IsCompleted &&
                (unexpected == null || unexpected.IsCompleted), limit))
                throw new InvalidOperationException("fixture cleanup jobs did not complete");
            drained = accepted.Status == TaskStatus.RanToCompletion && accepted.Result == 42;
            error = self.Exception?.GetBaseException().GetType().Name;
            stopped = worker!.Join(limit);
            if (!stopped) throw new InvalidOperationException("fixture worker did not stop");
            owner.Dispose();
            return new Observation(returned, blocked, pending, reject, drained, stopped, interrupted, error);
        }
        finally
        {
            release.Set();
            if (!stopped)
            {
                if (!interrupted && Volatile.Read(ref atDispose) != 0 &&
                    self != null && !self.IsCompleted && Waiting(worker))
                {
                    if (!reject) reject = RejectNewWork(owner, out _);
                    if (ConfirmedOwnJoin(worker, self, Volatile.Read(ref atDispose), reject))
                    {
                        try { worker!.Interrupt(); } catch (ThreadStateException) { }
                    }
                }
                _ = BoundedExternalDispose(owner, worker, limit);
            }
        }
    }

    internal static bool ExternalDisposeAndFaultControls()
    {
        var owner = new InferenceThread("needle-caller-dispose-control");
        var limit = TimeSpan.FromSeconds(30);
        bool stopped = false;
        try
        {
            var first = owner.Run(() => 7);
            var marker = new InvalidOperationException("ordinary worker failure");
            var failed = owner.Run<int>(() => throw marker);
            var next = owner.Run(() => 9);
            var stop = Task.Run(() => owner.Dispose());
            if (!SpinWait.SpinUntil(() => first.IsCompleted && failed.IsCompleted &&
                 next.IsCompleted && stop.IsCompleted, limit)) return false;
            stopped = stop.IsCompletedSuccessfully;
            if (first.Status != TaskStatus.RanToCompletion || first.Result != 7 ||
                failed.Exception?.GetBaseException() != marker ||
                next.Status != TaskStatus.RanToCompletion || next.Result != 9 || !stopped)
                return false;
            if (!RejectNewWork(owner, out _)) return false;
            owner.Dispose();
            return true;
        }
        catch (Exception) { return false; }
        finally { if (!stopped) _ = BoundedExternalDispose(owner, null, limit); }
    }
}

public sealed class InferenceThreadSelfDisposeTests
{
    [Fact]
    public void CallbackCanCloseOwnerWithoutJoiningItself()
    {
        var result = InferenceThreadSelfDisposeProbe.OwnCallbackDisposes();
        Assert.True(result.WorkerStopped && result.AcceptedJobCompleted, $"cleanup failed: {result}");
        Assert.True(result.Returned && !result.WorkerWaiting && result.RejectsNewWork &&
                    !result.InterruptedDuringCleanup && result.SelfError == null,
                    $"self dispose unexpectedly blocked: {result}");
    }

    [Fact]
    public void ExternalCloseStillDrainsAcceptedAndFaultedWork()
    {
        Assert.True(InferenceThreadSelfDisposeProbe.ExternalDisposeAndFaultControls());
    }

    [Fact]
    public void ConcurrentExternalCloseAfterSelfCloseWaitsForAcceptedWork()
    {
        Assert.True(InferenceThreadConcurrentCloseProbe.ExternalDisposersWaitForAcceptedFaultAndDrain());
    }
}

internal static class InferenceThreadConcurrentCloseProbe
{
    internal static bool ExternalDisposersWaitForAcceptedFaultAndDrain()
    {
        var limit = TimeSpan.FromSeconds(30);
        var owner = new InferenceThread("needle-close-after-self");
        using var entered = new ManualResetEventSlim();
        using var permitClose = new ManualResetEventSlim();
        using var draining = new ManualResetEventSlim();
        using var releaseDrain = new ManualResetEventSlim();
        int atDispose = 0, firstEntered = 0, secondEntered = 0;
        var marker = new InvalidOperationException("accepted worker fault");
        Thread? worker = null;
        Thread? first = null, second = null;
        Exception? firstError = null, secondError = null;
        Task<int>? self = null, fault = null, tail = null;
        bool stopped = false, closed = false;
        try
        {
            self = owner.Run(() =>
            {
                worker = Thread.CurrentThread;
                entered.Set();
                if (!permitClose.Wait(limit)) throw new InvalidOperationException("fixture close permit missing");
                Volatile.Write(ref atDispose, 1);
                owner.Dispose();
                return 41;
            });
            if (!entered.Wait(limit)) return false;
            fault = owner.Run<int>(() =>
            {
                draining.Set();
                if (!releaseDrain.Wait(limit)) throw new InvalidOperationException("fixture drain permit missing");
                throw marker;
            });
            tail = owner.Run(() => 42);
            permitClose.Set();
            if (!SpinWait.SpinUntil(() => Volatile.Read(ref atDispose) != 0, limit)) return false;
            if (!SpinWait.SpinUntil(() => self.IsCompleted ||
                InferenceThreadSelfDisposeProbe.Waiting(worker), limit)) return false;
            closed = InferenceThreadSelfDisposeProbe.RejectNewWork(owner, out _);
            if (!closed || InferenceThreadSelfDisposeProbe.ConfirmedOwnJoin(worker, self, Volatile.Read(ref atDispose), closed))
                return false;
            if (!draining.Wait(limit) || !SpinWait.SpinUntil(() => self.IsCompleted, limit) ||
                self.Status != TaskStatus.RanToCompletion || self.Result != 41) return false;
            first = new Thread(() =>
            {
                Volatile.Write(ref firstEntered, 1);
                try { owner.Dispose(); } catch (Exception e) { firstError = e; }
            }) { IsBackground = true };
            second = new Thread(() =>
            {
                Volatile.Write(ref secondEntered, 1);
                try { owner.Dispose(); } catch (Exception e) { secondError = e; }
            }) { IsBackground = true };
            first.Start();
            if (!SpinWait.SpinUntil(() => Volatile.Read(ref firstEntered) != 0, limit) ||
                !SpinWait.SpinUntil(() => !first.IsAlive || InferenceThreadSelfDisposeProbe.Waiting(first), limit) ||
                !InferenceThreadSelfDisposeProbe.Waiting(first) || fault.IsCompleted || tail.IsCompleted)
                return false;
            second.Start();
            if (!SpinWait.SpinUntil(() => Volatile.Read(ref secondEntered) != 0, limit) ||
                !SpinWait.SpinUntil(() => !second.IsAlive || InferenceThreadSelfDisposeProbe.Waiting(second), limit))
                return false;
            Thread.Yield();
            if (!InferenceThreadSelfDisposeProbe.Waiting(first) || !InferenceThreadSelfDisposeProbe.Waiting(second) ||
                fault.IsCompleted || tail.IsCompleted || !InferenceThreadSelfDisposeProbe.RejectNewWork(owner, out _))
                return false;
            releaseDrain.Set();
            bool firstEnded = first.Join(limit), secondEnded = second.Join(limit);
            stopped = worker!.Join(limit);
            return firstEnded && secondEnded && stopped && firstError == null && secondError == null &&
                fault.IsFaulted && fault.Exception?.GetBaseException() == marker &&
                tail.Status == TaskStatus.RanToCompletion && tail.Result == 42;
        }
        finally
        {
            permitClose.Set();
            releaseDrain.Set();
            if (!stopped)
            {
                if (Volatile.Read(ref atDispose) != 0 && self != null && !self.IsCompleted &&
                    InferenceThreadSelfDisposeProbe.Waiting(worker))
                {
                    if (!closed) closed = InferenceThreadSelfDisposeProbe.RejectNewWork(owner, out _);
                    if (InferenceThreadSelfDisposeProbe.ConfirmedOwnJoin(worker, self, Volatile.Read(ref atDispose), closed))
                    { try { worker!.Interrupt(); } catch (ThreadStateException) { } }
                }
                _ = InferenceThreadSelfDisposeProbe.BoundedExternalDispose(owner, worker, limit);
            }
            if (first != null && first.IsAlive) first.Join(limit);
            if (second != null && second.IsAlive) second.Join(limit);
            if (stopped) owner.Dispose();
        }
    }
}
