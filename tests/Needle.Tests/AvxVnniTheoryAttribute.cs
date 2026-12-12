using System.Runtime.Intrinsics.X86;
using Xunit;

namespace Needle.Tests;

public sealed class AvxVnniTheoryAttribute : TheoryAttribute
{
    public AvxVnniTheoryAttribute()
    {
        if (!AvxVnni.IsSupported) Skip = "This host has no AVX-VNNI, so GroupVnni cannot run on it.";
    }
}
