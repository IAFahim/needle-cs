using System;
using System.Reflection;
using Needle;
using NUnit.Framework;
using Unity.Burst;
using Unity.Burst.Intrinsics;
using UnityEngine;
using UnityEngine.Assemblies;

namespace Needle.BurstKernels.Tests
{
    public sealed class BurstKernelLifecycleTests
    {
        [TestCase("host")]
        [TestCase("net10-unmanaged")]
        public void RemovingBurstSlotsRestoresTheOriginalProviderAndKernels(string provider)
        {
            using var saved = new SavedKernels();
            Kernels.Reset();
            Kernels.Install(new KernelTable { Dot = 101, QuantizeInt8 = 102 }, provider);
            Metadata("QuantizeInt8Nearest").SetValue(null, (nint)103);
            if (provider == "net10-unmanaged")
            {
                Metadata("SidecarDecodeTeam").SetValue(null, (nint)104);
                Metadata("SidecarPrefillTeam").SetValue(null, (nint)105);
            }

            var registration = new BurstKernelRegistration();
            var table = Kernels.Active;
            table.AttentionTile = 201;
            table.MergePartials = 202;
            registration.Publish(table, provider + "+burst");
            table.RmsFakeA8 = 203;
            registration.Publish(table, provider + "+burst+rowops");

            registration.Reset();
            registration.Reset();

            Assert.AreEqual(provider, Kernels.Provider);
            Assert.AreEqual((nint)101, Kernels.Active.Dot);
            Assert.AreEqual((nint)102, Kernels.Active.QuantizeInt8);
            Assert.AreEqual((nint)103, Metadata("QuantizeInt8Nearest").GetValue(null));
            Assert.AreEqual((nint)0, Kernels.Active.AttentionTile);
            Assert.AreEqual((nint)0, Kernels.Active.MergePartials);
            Assert.AreEqual((nint)0, Kernels.Active.RmsFakeA8);
            if (provider == "net10-unmanaged")
            {
                Assert.AreEqual((nint)104, Metadata("SidecarDecodeTeam").GetValue(null));
                Assert.AreEqual((nint)105, Metadata("SidecarPrefillTeam").GetValue(null));
            }
        }

        [TestCase(false)]
        [TestCase(true)]
        public void CleanupKeepsReplacementPointersAndClearsOnlyTheRemainingBurstSlots(bool addMoreBurstSlots)
        {
            using var saved = new SavedKernels();
            Kernels.Reset();
            Kernels.Install(new KernelTable { Dot = 101 }, "host");
            var registration = new BurstKernelRegistration();
            var table = Kernels.Active;
            table.AttentionTile = 201;
            table.MergePartials = 202;
            table.QuantizeInt8 = 203;
            registration.Publish(table, "host+burst", nearest: 204);
            table.AttentionTile = 301;
            Kernels.Install(table, "replacement");
            if (addMoreBurstSlots)
            {
                table.BestProbability = 205;
                registration.Publish(table, "replacement+burst-misc");
            }

            registration.Reset();

            Assert.AreEqual("replacement", Kernels.Provider);
            Assert.AreEqual((nint)101, Kernels.Active.Dot);
            Assert.AreEqual((nint)301, Kernels.Active.AttentionTile);
            Assert.AreEqual((nint)0, Kernels.Active.MergePartials);
            Assert.AreEqual((nint)0, Kernels.Active.QuantizeInt8);
            Assert.AreEqual((nint)0, Kernels.Active.BestProbability);
            Assert.AreEqual((nint)0, Metadata("QuantizeInt8Nearest").GetValue(null));
        }

        static FieldInfo Metadata(string name) => typeof(Kernels).GetField(name, BindingFlags.Static | BindingFlags.NonPublic);

        sealed class SavedKernels : IDisposable
        {
            readonly KernelTable table = Kernels.Active;
            readonly string provider = Kernels.Provider;
            readonly object nearest = Metadata("QuantizeInt8Nearest").GetValue(null);
            readonly object decodeTeam = Metadata("SidecarDecodeTeam").GetValue(null);
            readonly object prefillTeam = Metadata("SidecarPrefillTeam").GetValue(null);

            public void Dispose()
            {
                Kernels.Reset();
                if (provider == null) Kernels.Active = table;
                else Kernels.Install(table, provider);
                Metadata("QuantizeInt8Nearest").SetValue(null, nearest);
                Metadata("SidecarDecodeTeam").SetValue(null, decodeTeam);
                Metadata("SidecarPrefillTeam").SetValue(null, prefillTeam);
            }
        }
    }

    public sealed unsafe class BurstPrepareConformance
    {
        [Test]
        public void FourBitConversionRoundsSignedMidpointsAndNonMidpoints()
        {
            v128 midpoints = BurstPrepare.ConvertScaledNeon(new v128(0.5f, 1.5f, -2.5f, -3.5f), true);
            v128 fractions = BurstPrepare.ConvertScaledNeon(new v128(0.75f, 2.25f, -0.75f, -2.25f), true);

            Assert.AreEqual((0, 2, -2, -4), (midpoints.SInt0, midpoints.SInt1, midpoints.SInt2, midpoints.SInt3));
            Assert.AreEqual((1, 2, -1, -2), (fractions.SInt0, fractions.SInt1, fractions.SInt2, fractions.SInt3));
        }

        [Test]
        public void TwoBitConversionPreservesTruncatedBytes()
        {
            v128 converted = BurstPrepare.ConvertScaledNeon(new v128(1.75f, 2.5f, -1.75f, -2.5f), false);
            CollectionAssert.AreEqual(new byte[] { 1, 2, 255, 254 },
                new byte[] { (byte)converted.SInt0, (byte)converted.SInt1, (byte)converted.SInt2, (byte)converted.SInt3 });
        }

        [TestCase(0)]
        [TestCase(4)]
        public void NeonHadamardTransformsAnImpulseIntoEveryCoefficient(int impulseIndex)
        {
            const int columns = 128;
            float* source = stackalloc float[columns];
            new Span<float>(source, columns).Clear();
            source[impulseIndex] = 1f;
            float* rotated = stackalloc float[columns];

            BurstPrepare.HadamardNeon(source, rotated);

            float magnitude = 1f / MathF.Sqrt(columns);
            for (int i = 0; i < columns; i++)
            {
                float expected = (i & impulseIndex) == 0 ? magnitude : -magnitude;
                Assert.AreEqual(expected, rotated[i], "coefficient " + i);
            }
        }

        [TestCase(2)]
        [TestCase(4)]
        public void PreparationTransformsAnImpulseIntoEveryCoefficient(int projectionBits)
        {
            const int columns = 128;
            float* source = stackalloc float[columns];
            new Span<float>(source, columns).Clear();
            source[0] = 5f;
            sbyte* values = stackalloc sbyte[columns];
            float scale = 0, offset = 0;
            var activations = new BurstActivations
            {
                Values = values, Scales = &scale, Offsets = &offset, Cols = columns,
                Groups = 1, Stride = 8, FourBitModel = projectionBits == 4
            };

            var prepare = BurstCompiler.CompileFunctionPointer<BurstPrepare.PrepareFn>(BurstPrepare.InvokePrepare);
            prepare.Invoke(source, 1, columns, projectionBits, &activations);

            for (int i = 0; i < columns; i++) Assert.AreEqual(127, values[i], "coefficient " + i);
            Assert.AreEqual(127 * columns * 63, offset);
        }
    }

    public sealed unsafe class BurstSoftmaxConformance
    {
        static delegate* unmanaged[Cdecl]<float*, int, void> InstalledFp()
        {
            BurstKernels.BurstKernelInstaller.EnsureInstalled();
            nint raw = Kernels.Active.Softmax;
            Assert.IsTrue(raw != 0, "Burst provider must install KernelTable.Softmax (H6: source compile).");
            return (delegate* unmanaged[Cdecl]<float*, int, void>)(void*)raw;
        }

        static void RunThroughTable(float[] s)
        {
            fixed (float* p = s)
            {
                InstalledFp()(p, s.Length);
            }
        }

        static void ReferenceSoftmax(float[] s)
        {
            float peak = float.NegativeInfinity;
            for (int i = 0; i < s.Length; i++) peak = Math.Max(peak, s[i]);
            float total = 0f;
            for (int i = 0; i < s.Length; i++)
            {
                s[i] = (float)Math.Exp(s[i] - peak);
                total += s[i];
            }
            for (int i = 0; i < s.Length; i++) s[i] /= total;
        }

        static double Cosine(float[] a, float[] b)
        {
            double ab = 0, aa = 0, bb = 0;
            for (int i = 0; i < a.Length; i++)
            {
                ab += (double)a[i] * b[i];
                aa += (double)a[i] * a[i];
                bb += (double)b[i] * b[i];
            }
            return ab / (Math.Sqrt(aa) * Math.Sqrt(bb));
        }

        static int ArgMax(float[] s)
        {
            int best = 0;
            for (int i = 1; i < s.Length; i++) if (s[i] > s[best]) best = i;
            return best;
        }

        struct XorShift64
        {
            ulong state;
            public XorShift64(ulong seed) { state = seed != 0 ? seed : 0x9E3779B97F4A7C15uL; }
            public ulong Next()
            {
                ulong x = state;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                state = x;
                return x;
            }
            public float NextFloat(float scale)
            {
                return ((float)(Next() >> 11) * (1f / 9007199254740992f) - 0.5f) * 2f * scale;
            }
        }

        [Test]
        public void SoftmaxGoldenValues()
        {
            float[] s = new float[] { 1f, 2f, 3f };
            RunThroughTable(s);
            Assert.AreEqual(0.09003057f, s[0], 1e-6f);
            Assert.AreEqual(0.24472848f, s[1], 1e-6f);
            Assert.AreEqual(0.66524094f, s[2], 1e-6f);
        }

        [Test]
        public void SoftmaxEdgeShapes()
        {
            float[] one = new float[] { -4f };
            RunThroughTable(one);
            Assert.AreEqual(1f, one[0], 1e-7f);
            float[] tied = new float[] { 2f, 2f, 2f, 2f, 2f, 2f, 2f };
            RunThroughTable(tied);
            for (int i = 0; i < tied.Length; i++) Assert.AreEqual(1f / 7f, tied[i], 1e-6f);
            Assert.AreEqual(0, ArgMax(tied));
            float[] cold = new float[] { -100f, -101f, -99f, -100.5f, -98f, -102f, -100f, -99.5f, -100.25f };
            RunThroughTable(cold);
            float sum = 0f;
            for (int i = 0; i < cold.Length; i++)
            {
                Assert.IsTrue(float.IsFinite(cold[i]), "clamp-range output must be finite");
                sum += cold[i];
            }
            Assert.AreEqual(1f, sum, 1e-5f);
        }

        [Test]
        public void SoftmaxParityRandom()
        {
            XorShift64 rng = new XorShift64(0x0DDD);
            foreach (int n in new int[] { 1, 3, 7, 8, 9, 17, 64, 100 })
            {
                float[] a = new float[n];
                float[] b = new float[n];
                for (int i = 0; i < n; i++) a[i] = b[i] = rng.NextFloat(4f);
                ReferenceSoftmax(a);
                RunThroughTable(b);
                Assert.GreaterOrEqual(Cosine(a, b), 0.99995, "N13 parity bound at n=" + n);
                Assert.AreEqual(ArgMax(a), ArgMax(b), "same argmax at n=" + n);
            }
        }

        static BurstKernelInstaller.SoftmaxFn FindNet10Softmax()
        {
            foreach (Assembly assembly in CurrentAssemblies.GetLoadedAssemblies())
            {
                if (!string.Equals(assembly.GetName().Name, "Needle.Inference.Net10", StringComparison.OrdinalIgnoreCase))
                    continue;

                MethodInfo softmax = assembly.GetType("Needle.Ops")?.GetMethod("Softmax",
                    BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public,
                    null, new Type[] { typeof(float*), typeof(int) }, null);
                Assert.IsNotNull(softmax, "Needle.Inference.Net10 must provide Needle.Ops.Softmax.");
                return (BurstKernelInstaller.SoftmaxFn)softmax.CreateDelegate(typeof(BurstKernelInstaller.SoftmaxFn));
            }

            return null;
        }

        static void RunSoftmax(float[] values, BurstKernelInstaller.SoftmaxFn softmax)
        {
            fixed (float* source = values)
                softmax(source, values.Length);
        }

        static void OracleSoftmax(float[] values, BurstKernelInstaller.SoftmaxFn net10Softmax)
        {
            if (net10Softmax == null) ReferenceSoftmax(values);
            else RunSoftmax(values, net10Softmax);
        }

        static void Accumulate(float[] a, float[] b, ref float worst, ref int exact, ref int total)
        {
            for (int i = 0; i < a.Length; i++)
            {
                float d = Math.Abs(a[i] - b[i]);
                if (d > worst) worst = d;
                if (d == 0f) exact++;
                total++;
            }
        }

        [Test]
        public void SoftmaxMatchesNet10BitwiseProbe()
        {
            int lane = BurstKernels.BurstKernelInstaller.CompiledLane();
            Debug.Log("[needle] H7-softmax lane=" + lane + " (2=x86-avx2-fma,1=arm-neon,0=scalar)");
            Assert.AreNotEqual(0, lane, "H7 probe must exercise a compiled vector lane; a scalar run proves nothing about reduction order.");
            var net10Softmax = FindNet10Softmax();
            Debug.Log("[needle] H7-softmax oracle=" + (net10Softmax != null ? "net10-Ops.Softmax" : "scalar-sequential"));
            var burstSoftmax = BurstCompiler.CompileFunctionPointer<BurstKernelInstaller.SoftmaxFn>(BurstSoftmax.Invoke).Invoke;
            XorShift64 rng = new XorShift64(0xB17);
            float worst = 0f;
            int exact = 0;
            int total = 0;
            foreach (int n in new int[] { 4, 7, 8, 16, 31, 33, 64, 257 })
            {
                for (int rep = 0; rep < 4; rep++)
                {
                    float[] a = new float[n];
                    float[] b = new float[n];
                    for (int i = 0; i < n; i++) a[i] = b[i] = rng.NextFloat(6f);
                    OracleSoftmax(a, net10Softmax);
                    RunSoftmax(b, burstSoftmax);
                    Accumulate(a, b, ref worst, ref exact, ref total);
                    Assert.GreaterOrEqual(Cosine(a, b), 0.99995, "parity at n=" + n);
                }
            }
            foreach (int n in new int[] { 8, 33, 257 })
            {
                float[] a = new float[n];
                float[] b = new float[n];
                for (int i = 0; i < n; i++) a[i] = b[i] = rng.NextFloat(1f);
                OracleSoftmax(a, net10Softmax);
                RunSoftmax(b, burstSoftmax);
                Accumulate(a, b, ref worst, ref exact, ref total);
                Assert.GreaterOrEqual(Cosine(a, b), 0.99995, "parity moderate-span n=" + n);
                for (int i = 0; i < n; i++)
                {
                    float v = (i % 2 == 0 ? 20f : -20f) + rng.NextFloat(1f);
                    a[i] = b[i] = v;
                }
                OracleSoftmax(a, net10Softmax);
                RunSoftmax(b, burstSoftmax);
                Accumulate(a, b, ref worst, ref exact, ref total);
                Assert.GreaterOrEqual(Cosine(a, b), 0.99995, "parity alternating n=" + n);
                for (int i = 0; i < n; i++)
                {
                    float v = (i % 3 == 0) ? 0f : -87f + (i % 5);
                    a[i] = b[i] = v;
                }
                OracleSoftmax(a, net10Softmax);
                RunSoftmax(b, burstSoftmax);
                Accumulate(a, b, ref worst, ref exact, ref total);
                Assert.GreaterOrEqual(Cosine(a, b), 0.99995, "parity denormal-edge n=" + n);
            }
            Debug.Log("[needle] H7-softmax maxAbsDiff=" + worst.ToString("R") + " exactLanes=" + exact + "/" + total);
        }

        [Test]
        public void SoftmaxCallOverheadReport()
        {
            double ns = BurstKernels.BurstKernelInstaller.MeasureSoftmaxCallOverheadNs(8, 200000);
            Debug.Log("[needle] H5-softmax-fp nsPerCall=" + ns.ToString("F1")
                + " verdict=" + (ns < 100.0 ? "HOLDS(<100ns)" : "FAIL(>=100ns)"));
            Assert.Less(ns, 1000.0, "FP call must be a raw indirect call, not a managed transition.");
        }

        [Test]
        public void BurstProviderReport()
        {
            BurstKernels.BurstKernelInstaller.EnsureInstalled();
            string report = BurstKernels.BurstKernelInstaller.Describe();
            Debug.Log("[needle] " + report);
            Assert.IsTrue(report.Contains("provider="), "Describe must name the provider.");
            Assert.IsTrue(BurstKernels.BurstKernelInstaller.IsInstalled, "Softmax slot must be installed.");
        }
    }
}
