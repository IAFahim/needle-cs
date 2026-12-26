global using NoAutoStaticsCleanup = Unity.Scripting.LifecycleManagement.NoAutoStaticsCleanupAttribute;

#if NET10_0_OR_GREATER && !ENABLE_IL2CPP
using System;

namespace Needle
{
    public static partial class Kernels
    {
        [NoAutoStaticsCleanup]
        static readonly object InstallGate = new();

        static unsafe bool TryInstallCompiledKernels()
        {
            if (IsInstalled) return Provider == "net10-unmanaged";
            if (!Active.IsEmpty || Environment.GetEnvironmentVariable("NEEDLE_FORCE_BURST") != null) return false;
            lock (InstallGate)
            {
                if (IsInstalled || !Active.IsEmpty) return Provider == "net10-unmanaged";
                KernelTable table = default;
                Net10KernelExports.Fill((nint)(&table), KernelTable.FieldCount);
                nint* projection = stackalloc nint[3];
                Net10KernelExports.FillProjectionAbi((nint)projection, ProjectionKernelAbi);
                table.MatMulRows = projection[0];
                table.Prepare = projection[1];
                Install(table, "net10-unmanaged");
                return true;
            }
        }
    }
}
#endif

namespace Unity.Scripting.LifecycleManagement
{
    [System.AttributeUsage(System.AttributeTargets.Field | System.AttributeTargets.Property)]
    internal sealed class NoAutoStaticsCleanupAttribute : System.Attribute
    {
    }
}
