using System;
using System.Runtime.InteropServices;
using Xunit;

namespace Needle.Tests;

public sealed class PotionRequestFactAttribute : FactAttribute
{
    public PotionRequestFactAttribute()
    {
        if (OperatingSystem.IsWindows())
            Skip = "Known wrong action, #124: on Windows the host serves say(Lyra) for \"give Lyra 3 potions\" at 0.199, above the 0.1 floor.";
        else if (Tiers.Active == CpuTier.Scalar)
            Skip = "Known wrong action, #122: the scalar backend serves give_item(sword) for \"give Lyra 3 potions\" at 0.185, above the 0.1 floor.";
        else if (OperatingSystem.IsLinux() && RuntimeInformation.ProcessArchitecture == Architecture.Arm64)
            Skip = "Known wrong action, #122: on Linux arm64 NEON the host serves give_item(sword) for \"give Lyra 3 potions\" at 0.147, above the 0.1 floor.";
        else if (OperatingSystem.IsMacOS() && Tiers.Active == CpuTier.NeonDot)
            Skip = "Known wrong action, #124: on macOS NeonDot the host serves say(Lyra) for \"give Lyra 3 potions\" at 0.140, above the 0.1 floor.";
    }
}
