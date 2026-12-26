#if NET10_0_OR_GREATER && !ENABLE_IL2CPP
#define NEEDLE_SIMD
#endif
using System;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;

using NoAutoStaticsCleanup = Unity.Scripting.LifecycleManagement.NoAutoStaticsCleanupAttribute;

namespace Needle
{

public static partial class Kernels
{
    internal const int CoarseTeamAbi = 3;
    internal const int ProjectionKernelAbi = 1;

#if !NEEDLE_SIMD
#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly object InitGate = new();
#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static volatile bool defaultResolved;
#endif

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    internal static nint SidecarDecodeTeam;
#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    internal static nint SidecarPrefillTeam;
#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    internal static nint QuantizeInt8Nearest;

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    public static KernelTable Active;

#if NEEDLE_SOURCE_HOST && NEEDLE_SIMD
    static readonly KernelTable Direct = default;
    [NoAutoStaticsCleanup]
    static bool useCompiledKernels;

    internal static ref readonly KernelTable Dispatch =>
        ref (useCompiledKernels ? ref Direct : ref Active);
#else
    internal static ref readonly KernelTable Dispatch => ref Active;
#endif

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    public static string? Provider { get; private set; }

    public static bool IsInstalled => Provider != null;

    public static void Install(in KernelTable table, string? provider = null)
    {
        if (table.QuantizeInt8 != Active.QuantizeInt8) QuantizeInt8Nearest = 0;
#if NEEDLE_SOURCE_HOST && NEEDLE_SIMD
        useCompiledKernels = provider == "net10-unmanaged";
#endif
        Active = table;
        Provider = provider ?? "custom";
        if (Provider != "net10-unmanaged")
        {
            SidecarDecodeTeam = 0;
            SidecarPrefillTeam = 0;
        }
    }

    public static void Reset()
    {
#if NEEDLE_SOURCE_HOST && NEEDLE_SIMD
        useCompiledKernels = false;
#endif
        Active = default;
        Provider = null;
        SidecarDecodeTeam = 0;
        SidecarPrefillTeam = 0;
        QuantizeInt8Nearest = 0;
#if !NEEDLE_SIMD
        defaultResolved = false;
#endif
    }

    public static bool TryInstallSidecar()
    {
#if NEEDLE_SOURCE_HOST && NEEDLE_SIMD
        return TryInstallCompiledKernels();
#elif NEEDLE_SIMD
        return false;
#else
        if (Environment.GetEnvironmentVariable("NEEDLE_FORCE_BURST") != null) return false;
        if (Provider == "portable") Reset();
        if (IsInstalled || !Active.IsEmpty) return Provider == "net10-unmanaged";
        lock (InitGate)
        {
            if (Provider == "portable") Reset();
            if (IsInstalled || !Active.IsEmpty) return Provider == "net10-unmanaged";
            if (TryInstallNet10Sidecar())
            {
                defaultResolved = true;
                return true;
            }
            return false;
        }
#endif
    }

    internal static unsafe void EnsureDefault()
    {
#if NEEDLE_SOURCE_HOST && NEEDLE_SIMD
        TryInstallCompiledKernels();
#elif !NEEDLE_SIMD
        if (defaultResolved || !Active.IsEmpty || IsInstalled) return;
        lock (InitGate)
        {
            if (defaultResolved || !Active.IsEmpty || IsInstalled) return;
            defaultResolved = true;
            if (Environment.GetEnvironmentVariable("NEEDLE_SCALAR") != null) return;
            if (TryInstallNet10Sidecar()) return;
            PortableKernels.TryInstall();
        }
#endif
    }

#if NEEDLE_SOURCE_HOST && !NEEDLE_SIMD
    static bool TryInstallNet10Sidecar() => false;
#elif !NEEDLE_SIMD
    static unsafe bool TryInstallNet10Sidecar()
    {
        if (Environment.Version.Major < 8) return false;
        if (Environment.GetEnvironmentVariable("NEEDLE_FORCE_BURST") != null) return false;
        try
        {
            Assembly? asm = null;
            foreach (var loaded in AppDomain.CurrentDomain.GetAssemblies())
            {
                if (string.Equals(loaded.GetName().Name, "Needle.Inference.Net10", StringComparison.OrdinalIgnoreCase))
                {
                    asm = loaded;
                    break;
                }
            }
            if (asm == null)
            {
                var location = typeof(Kernels).Assembly.Location;
                var asmDir = string.IsNullOrEmpty(location) ? null : Path.GetDirectoryName(location);
                var baseDir = AppContext.BaseDirectory;
                string?[] candidates =
                {
                    asmDir != null ? Path.Combine(asmDir, "Needle.Inference.Net10.dll") : null,
                    !string.IsNullOrEmpty(baseDir) ? Path.Combine(baseDir, "Needle.Inference.Net10.dll") : null,
                    asmDir != null ? Path.Combine(asmDir, "..", "net10.0", "Needle.Inference.Net10.dll") : null,
                    Path.GetFullPath(Path.Combine("Packages", "com.needle.inference", "Runtime", "Plugins", "net10.0", "Needle.Inference.Net10.dll")),
                };
                for (var i = 0; i < candidates.Length; i++)
                {
                    var path = candidates[i];
                    if (string.IsNullOrEmpty(path) || !File.Exists(path)) continue;
                    asm = Assembly.LoadFrom(path);
                    break;
                }
            }
            if (asm == null) return false;
            var exports = asm.GetType("Needle.Net10KernelExports", false);
            var fill = exports?.GetMethod("Fill", BindingFlags.Public | BindingFlags.Static);
            if (fill == null) return false;
            KernelTable table = default;
            fill.Invoke(null, new object[] { (nint)(&table), KernelTable.FieldCount });
            if (table.IsEmpty) return false;
            var fillProjection = exports?.GetMethod("FillProjectionAbi", BindingFlags.Public | BindingFlags.Static, null, new[] { typeof(nint), typeof(int) }, null);
            nint quantizeInt8Nearest = 0;
            if (fillProjection != null)
            {
                var slots = stackalloc nint[3];
                new Span<nint>(slots, 3).Clear();
                fillProjection.Invoke(null, new object[] { (nint)slots, ProjectionKernelAbi });
                if (slots[0] != 0 && slots[1] != 0 && slots[2] != 0)
                {
                    table.MatMulRows = slots[0];
                    table.Prepare = slots[1];
                    quantizeInt8Nearest = slots[2];
                }
            }
            Install(table, "net10-unmanaged");
            QuantizeInt8Nearest = quantizeInt8Nearest;
            if (Environment.GetEnvironmentVariable("NEEDLE_NO_COARSE_SIDECAR") == null)
            {
                var fillTeam = exports?.GetMethod("FillTeamAbi", BindingFlags.Public | BindingFlags.Static, null, new[] { typeof(nint), typeof(int), typeof(int) }, null);
                if (fillTeam != null)
                {
                    var slots = stackalloc nint[2];
                    slots[0] = 0;
                    slots[1] = 0;
                    fillTeam.Invoke(null, new object[] { (nint)slots, Unsafe.SizeOf<EngineCore<NoClock>.DecodeJob>(), CoarseTeamAbi });
                    SidecarDecodeTeam = slots[0];
                    SidecarPrefillTeam = slots[1];
                }
            }
            return true;
        }
        catch
        {
            return false;
        }
    }
#endif
}
}

namespace Unity.Scripting.LifecycleManagement
{
    [System.AttributeUsage(System.AttributeTargets.Field | System.AttributeTargets.Property)]
    file sealed class NoAutoStaticsCleanupAttribute : System.Attribute
    {
    }
}
