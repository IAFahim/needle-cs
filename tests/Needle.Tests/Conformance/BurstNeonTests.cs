using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Unity.Burst.Intrinsics;
using Xunit;

namespace Needle.Tests.Conformance;

public sealed unsafe class BurstNeonTests
{
    const int Dim = 512;
    const float Tolerance = 2e-6f;

    delegate v128 Map(v128 x);
    delegate void InPlace(float* x, int n);
    delegate void Gated(float* x, float* gate, int n);
    delegate void Condition(float* condV, float* input, int dim, float* weights);
    delegate void Activate(int* permutation, float* source, float* d2, float* weights, float* condU, float* b2, int width, float* destination);

    static readonly (string Class, string[] Methods)[] Tested =
    {
        ("BurstSoftmax", new[] { "ExpNeon", "SoftmaxNeon" }),
        ("BurstRowOps", new[] { "GateFakeA8Neon" }),
        ("BurstMlp", new[] { "SoftmaxNeon", "ConditionWeightsNeon", "PermuteModulateActivateNeon" }),
    };

    static readonly Lazy<Assembly> NeonKernels = new(CompileNeonKernels);

    static Assembly CompileNeonKernels()
    {
        var parse = new CSharpParseOptions(LanguageVersion.CSharp9);
        var kernels = Tested.Select(t => CSharpSyntaxTree.ParseText(WithCallees(t.Class, t.Methods, parse), parse));
        var references = ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!).Split(Path.PathSeparator)
            .Append(typeof(v128).Assembly.Location).Distinct().Select(path => MetadataReference.CreateFromFile(path));
        var compilation = CSharpCompilation.Create("BurstNeonKernels", kernels, references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, allowUnsafe: true, optimizationLevel: OptimizationLevel.Release));
        using var image = new MemoryStream();
        var result = compilation.Emit(image);
        Assert.True(result.Success, string.Join("\n", result.Diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error)));
        return Assembly.Load(image.ToArray());
    }

    static string WithCallees(string className, string[] methods, CSharpParseOptions parse)
    {
        using var stream = typeof(BurstNeonTests).Assembly.GetManifestResourceStream(className + ".cs")!;
        using var reader = new StreamReader(stream);
        var kernel = CSharpSyntaxTree.ParseText(reader.ReadToEnd(), parse).GetRoot().DescendantNodes()
            .OfType<ClassDeclarationSyntax>().Single(c => c.Identifier.Text == className);
        var byName = kernel.Members.OfType<MethodDeclarationSyntax>().ToLookup(m => m.Identifier.Text);
        var wanted = new List<string>(methods);
        for (var i = 0; i < wanted.Count; i++)
            wanted.AddRange(byName[wanted[i]].SelectMany(m => m.DescendantNodes().OfType<IdentifierNameSyntax>())
                .Select(name => name.Identifier.Text).Where(name => byName.Contains(name) && !wanted.Contains(name)).Distinct().ToList());
        var constants = kernel.Members.OfType<FieldDeclarationSyntax>().Where(f => f.Modifiers.Any(SyntaxKind.ConstKeyword));
        return "using System; using Unity.Burst.Intrinsics; namespace Needle.BurstKernels { static unsafe class " + className + " {"
            + string.Concat(constants.Concat<MemberDeclarationSyntax>(wanted.SelectMany(name => byName[name])).Select(m => m.ToFullString())) + "} }";
    }

    static T Kernel<T>(string className, string method) where T : Delegate =>
        NeonKernels.Value.GetType("Needle.BurstKernels." + className, true)!
            .GetMethod(method, BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)!.CreateDelegate<T>();

    static float[] Uniform(ulong seed, int n, float scale)
    {
        var rng = new XorShift64(seed);
        return Enumerable.Range(0, n).Select(_ => rng.NextFloat(scale)).ToArray();
    }

    [Fact]
    public void ExpMatchesMathOverItsWholeRange()
    {
        var exp = Kernel<Map>("BurstSoftmax", "ExpNeon");
        for (var x = -87f; x <= 88f; x += 0.0625f)
        {
            var expected = MathF.Exp(x);
            var actual = exp(Arm.Neon.vdupq_n_f32(x)).Float(0);
            Assert.True(MathF.Abs(actual - expected) <= Tolerance * expected, $"exp({x}) = {actual}, expected {expected}");
        }
    }

    [Theory]
    [InlineData("BurstSoftmax")]
    [InlineData("BurstMlp")]
    public void SoftmaxMatchesTheScalarCore(string className)
    {
        var expected = Uniform(0x50F7, 23, 6f);
        var actual = (float[])expected.Clone();
        fixed (float* e = expected, a = actual)
        {
            Scalar.Softmax(e, expected.Length);
            Kernel<InPlace>(className, "SoftmaxNeon")(a, actual.Length);
            ConformanceAssert.Close(e, a, actual.Length, Tolerance, className);
        }
    }

    [Fact]
    public void GateMatchesTheScalarCoreForOpenAndClosedGates()
    {
        var gate = Uniform(0x6A7E, Dim, 8f);
        var expected = Uniform(0x1234, Dim, 1f);
        var actual = (float[])expected.Clone();
        fixed (float* g = gate, e = expected, a = actual)
        {
            Scalar.GateFakeA8(e, g, Dim);
            Kernel<Gated>("BurstRowOps", "GateFakeA8Neon")(a, g, Dim);
            ConformanceAssert.Close(e, a, Dim, Tolerance, "gate");
        }
    }

    [Fact]
    public void MlpConditionWeightsMatchTheScalarCore()
    {
        float[] condV = Uniform(0xC0D, Dim * 8, 0.3f), input = Uniform(0x17, Dim, 1f), expected = new float[8], actual = new float[8];
        fixed (float* c = condV, x = input, e = expected, a = actual)
        {
            Scalar.ConditionWeights(c, x, Dim, e);
            Kernel<Condition>("BurstMlp", "ConditionWeightsNeon")(c, x, Dim, a);
            ConformanceAssert.Close(e, a, 8, 1e-5f, "condition weights");
        }
    }

    [Fact]
    public void MlpActivationMatchesTheScalarCore()
    {
        float[] source = Uniform(1, Dim, 4f), d2 = Uniform(2, Dim, 1.5f), weights = Uniform(3, 8, 0.5f), condU = Uniform(4, Dim * 8, 0.5f), b2 = Uniform(5, Dim, 1f);
        float[] expected = new float[Dim], actual = new float[Dim];
        var permutation = Enumerable.Range(0, Dim).Select(i => i * 7 % Dim).ToArray();
        fixed (int* p = permutation)
        fixed (float* s = source, d = d2, w = weights, u = condU, b = b2, e = expected, a = actual)
        {
            Scalar.PermuteModulateActivate(p, s, d, w, u, b, Dim, e);
            Kernel<Activate>("BurstMlp", "PermuteModulateActivateNeon")(p, s, d, w, u, b, Dim, a);
            ConformanceAssert.Close(e, a, Dim, Tolerance, "activation");
        }
    }
}
