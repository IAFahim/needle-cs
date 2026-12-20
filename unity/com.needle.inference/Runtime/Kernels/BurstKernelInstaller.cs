using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Unity.Burst;
using Unity.Scripting.LifecycleManagement;
using UnityEngine;

namespace Needle.BurstKernels
{
    public static unsafe partial class BurstKernelInstaller
    {
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void SoftmaxFn(float* s, int n);

        [AutoStaticsCleanup]
        static bool installAttempted;

        [AutoStaticsCleanup]
        static nint laneFp;

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate int LaneFn();

        public static bool IsInstalled => Kernels.Active.Softmax != 0 && Kernels.Active.MatMulRows != 0;

        public static void EnsureInstalled()
        {
            if (Kernels.Provider == "portable")
                Kernels.Reset();
            Kernels.TryInstallSidecar();
            if (Kernels.Active.Softmax == 0)
            {
                FunctionPointer<SoftmaxFn> compiled =
                    BurstCompiler.CompileFunctionPointer<SoftmaxFn>(BurstSoftmax.Invoke);
                if (!compiled.IsCreated)
                    throw new InvalidOperationException(
                        "N31: Burst refused to compile BurstSoftmax.Invoke. " +
                        "The kernel must live in package source (H6); " +
                        "a precompiled DLL entry cannot be compiled.");
                KernelTable table = Kernels.Active;
                table.Softmax = (nint)compiled.Value;
                BurstKernelLifecycle.Publish(table, Kernels.IsInstalled ? Kernels.Provider + "+burst" : "burst");
            }
            if (RuntimeInformation.ProcessArchitecture == Architecture.Arm64)
                BurstGemvNeon.Install();
            else
                BurstGemvTileX86.Install();
            BurstPrepare.Install();
            BurstRowOps.Install();
            BurstAttention.Install();
            BurstMlpInstaller.EnsureInstalled();
            BurstMisc.Install();
            if (laneFp == 0)
            {
                FunctionPointer<LaneFn> lane =
                    BurstCompiler.CompileFunctionPointer<LaneFn>(BurstSoftmax.Lane);
                if (!lane.IsCreated)
                    throw new InvalidOperationException("N31: Burst refused to compile BurstSoftmax.Lane.");
                laneFp = (nint)lane.Value;
            }
            installAttempted = true;
        }

        public static int CompiledLane()
        {
            EnsureInstalled();
            if (laneFp == 0) return -1;
            delegate* unmanaged[Cdecl]<int> fp = (delegate* unmanaged[Cdecl]<int>)(void*)laneFp;
            return fp();
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        static void AutoInstall()
        {
            if (installAttempted) return;
            try
            {
                EnsureInstalled();
            }
            catch (Exception e)
            {
                UnityEngine.Debug.LogWarning("[needle] Burst kernel install failed, using Scalar: " + e.Message);
            }
        }

        public static string Describe()
        {
            int compiled = CompiledLane();
            string lane = compiled == 2 ? "x86-avx2-fma" : compiled == 1 ? "arm-neon" : compiled == 0 ? "scalar" : "unknown";
            return NeedleRuntime.Describe() + " burstLane=" + lane
                + " burstEnabled=" + (BurstCompiler.IsEnabled ? "1" : "0");
        }

        public static double MeasureSoftmaxCallOverheadNs(int n = 8, int calls = 200000)
        {
            if (n < 1 || n > 64) throw new ArgumentOutOfRangeException("n");
            EnsureInstalled();
            delegate* unmanaged[Cdecl]<float*, int, void> fp =
                (delegate* unmanaged[Cdecl]<float*, int, void>)(void*)Kernels.Active.Softmax;
            float* buf = stackalloc float[64];
            for (int i = 0; i < 64; i++) buf[i] = (i % 7) * 0.25f - 0.5f;
            for (int w = 0; w < 1000; w++) fp(buf, n);
            Stopwatch stopwatch = Stopwatch.StartNew();
            for (int c = 0; c < calls; c++) fp(buf, n);
            stopwatch.Stop();
            double nsPerCall = (double)stopwatch.ElapsedTicks * 1000000000.0 / Stopwatch.Frequency / calls;
            return nsPerCall;
        }
    }

    internal static partial class BurstKernelLifecycle
    {
        [NoAutoStaticsCleanup]
        static readonly BurstKernelRegistration registration = new BurstKernelRegistration();

        internal static void Publish(in KernelTable table, string provider, nint nearest = 0) =>
            registration.Publish(table, provider, nearest);

        [OnEnteringPlayMode]
        [OnExitingPlayMode]
        [OnCodeUnloading]
        internal static void ResetPublishedKernels() => registration.Reset();
    }

    internal sealed class BurstKernelRegistration
    {
        KernelTable owned;
        KernelTable previous;
        string previousProvider;
        string publishedProvider;
        nint previousNearest;
        nint previousDecodeTeam;
        nint previousPrefillTeam;

        internal void Publish(in KernelTable table, string provider, nint nearest = 0)
        {
            var active = Kernels.Active;
            if (publishedProvider == null || publishedProvider != Kernels.Provider)
            {
                previous = active;
                RemoveOwned(ref previous);
                previousProvider = Kernels.Provider;
                previousNearest = previous.QuantizeInt8 == active.QuantizeInt8 ? Kernels.QuantizeInt8Nearest : 0;
                previousDecodeTeam = Kernels.SidecarDecodeTeam;
                previousPrefillTeam = Kernels.SidecarPrefillTeam;
            }

            var next = table;
            var currentSlots = Slots(ref active);
            var nextSlots = Slots(ref next);
            var ownedSlots = Slots(ref owned);
            for (int i = 0; i < nextSlots.Length; i++)
                if (currentSlots[i] == 0 && nextSlots[i] != 0) ownedSlots[i] = nextSlots[i];

            Kernels.Install(table, provider);
            if (nearest != 0) Kernels.QuantizeInt8Nearest = nearest;
            publishedProvider = Kernels.Provider;
        }

        internal void Reset()
        {
            if (publishedProvider == null) return;

            var active = Kernels.Active;
            var remaining = active;
            bool changed = RemoveOwned(ref remaining);
            if (Kernels.Provider == publishedProvider && Slots(ref previous).SequenceEqual(Slots(ref remaining)))
            {
                if (previousProvider == null)
                {
                    Kernels.Reset();
                    Kernels.Active = remaining;
                }
                else
                    Kernels.Install(remaining, previousProvider);

                Kernels.QuantizeInt8Nearest = previousNearest;
                Kernels.SidecarDecodeTeam = previousDecodeTeam;
                Kernels.SidecarPrefillTeam = previousPrefillTeam;
            }
            else if (changed)
            {
                if (active.QuantizeInt8 != remaining.QuantizeInt8) Kernels.QuantizeInt8Nearest = 0;
                Kernels.Active = remaining;
            }

            owned = default;
            previous = default;
            previousProvider = null;
            publishedProvider = null;
            previousNearest = previousDecodeTeam = previousPrefillTeam = 0;
        }

        bool RemoveOwned(ref KernelTable table)
        {
            var slots = Slots(ref table);
            var ownedSlots = Slots(ref owned);
            bool changed = false;
            for (int i = 0; i < slots.Length; i++)
            {
                if (slots[i] == 0 || slots[i] != ownedSlots[i]) continue;
                slots[i] = 0;
                changed = true;
            }
            return changed;
        }

        static Span<nint> Slots(ref KernelTable table) =>
            MemoryMarshal.Cast<KernelTable, nint>(MemoryMarshal.CreateSpan(ref table, 1));
    }
}
