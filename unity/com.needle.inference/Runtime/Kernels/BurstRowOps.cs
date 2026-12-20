using System;
using System.Runtime.InteropServices;
using Unity.Burst;
using Unity.Burst.Intrinsics;

namespace Needle.BurstKernels
{
    [BurstCompile]
    public static unsafe class BurstRowOps
    {
        const float RmsEpsilon = 1e-6f;

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeRmsFakeA8(float* x, int n, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { RmsFakeA8X86(x, n, destination); return; }
            if (Arm.Neon.IsNeonSupported) { RmsFakeA8Neon(x, n, destination); return; }
            RmsFakeA8Scalar(x, n, destination);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeCenteredRmsFakeA8(float* x, float* scale, int n, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { CenteredRmsFakeA8X86(x, scale, n, destination); return; }
            if (Arm.Neon.IsNeonSupported) { CenteredRmsFakeA8Neon(x, scale, n, destination); return; }
            CenteredRmsFakeA8Scalar(x, scale, n, destination);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeGateFakeA8(float* x, float* gate, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { GateFakeA8X86(x, gate, n); return; }
            if (Arm.Neon.IsNeonSupported) { GateFakeA8Neon(x, gate, n); return; }
            GateFakeA8Scalar(x, gate, n);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokePostNormAdd(float* residual, float* x, float* scale, float gate, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { PostNormAddX86(residual, x, scale, gate, n); return; }
            if (Arm.Neon.IsNeonSupported) { PostNormAddNeon(residual, x, scale, gate, n); return; }
            PostNormAddScalar(residual, x, scale, gate, n);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeCombineDiff4(float* s, int dim, float w0, float w1, float w2, float w3, float* x, float* u, float post, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { CombineDiff4X86(s, dim, w0, w1, w2, w3, x, u, post, destination); return; }
            if (Arm.Neon.IsNeonSupported) { CombineDiff4Neon(s, dim, w0, w1, w2, w3, x, u, post, destination); return; }
            CombineDiff4Scalar(s, dim, w0, w1, w2, w3, x, u, post, destination);
        }
        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeMix4(float* s, int dim, float w0, float w1, float w2, float w3, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { Mix4X86(s, dim, w0, w1, w2, w3, destination); return; }
            if (Arm.Neon.IsNeonSupported) { Mix4Neon(s, dim, w0, w1, w2, w3, destination); return; }
            Mix4Scalar(s, dim, w0, w1, w2, w3, destination);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeCombine4(float* s, int dim, float w0, float w1, float w2, float w3, float* y, float post, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { Combine4X86(s, dim, w0, w1, w2, w3, y, post, destination); return; }
            if (Arm.Neon.IsNeonSupported) { Combine4Neon(s, dim, w0, w1, w2, w3, y, post, destination); return; }
            Combine4Scalar(s, dim, w0, w1, w2, w3, y, post, destination);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeTaps3(float* taps, int width, float* current, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { Taps3X86(taps, width, current, destination); return; }
            if (Arm.Neon.IsNeonSupported) { Taps3Neon(taps, width, current, destination); return; }
            Taps3Scalar(taps, width, current, destination);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeRope(float* x, int heads, int headDim, float* cos, float* sin)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { RopeX86(x, heads, headDim, cos, sin); return; }
            if (Arm.Neon.IsNeonSupported) { RopeNeon(x, heads, headDim, cos, sin); return; }
            RopeScalar(x, heads, headDim, cos, sin);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeZeroCenteredRms(float* x, float* scale, int n, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { ZeroCenteredRmsX86(x, scale, n, destination); return; }
            if (Arm.Neon.IsNeonSupported) { ZeroCenteredRmsNeon(x, scale, n, destination); return; }
            ZeroCenteredRmsScalar(x, scale, n, destination);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeRmsUnit(float* x, int n, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { RmsUnitX86(x, n, destination); return; }
            if (Arm.Neon.IsNeonSupported) { RmsUnitNeon(x, n, destination); return; }
            RmsUnitScalar(x, n, destination);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static float InvokeDot(float* a, float* b, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) return DotX86(a, b, n);
            if (Arm.Neon.IsNeonSupported) return DotNeon(a, b, n);
            return DotScalar(a, b, n);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeAddScaled(float* destination, float* x, float scale, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { AddScaledX86(destination, x, scale, n); return; }
            if (Arm.Neon.IsNeonSupported) { AddScaledNeon(destination, x, scale, n); return; }
            AddScaledScalar(destination, x, scale, n);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeScaleAdd(float* destination, float scale, float* x, float xScale, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { ScaleAddX86(destination, scale, x, xScale, n); return; }
            if (Arm.Neon.IsNeonSupported) { ScaleAddNeon(destination, scale, x, xScale, n); return; }
            ScaleAddScalar(destination, scale, x, xScale, n);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeMultiplyAccumulate(float* destination, float* a, float* b, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { MultiplyAccumulateX86(destination, a, b, n); return; }
            if (Arm.Neon.IsNeonSupported) { MultiplyAccumulateNeon(destination, a, b, n); return; }
            MultiplyAccumulateScalar(destination, a, b, n);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static float InvokeQuantizeInt8(float* x, int n, sbyte* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) return QuantizeInt8X86(x, n, destination);
            if (Arm.Neon.IsNeonSupported) return QuantizeInt8Neon(x, n, destination);
            return QuantizeInt8Scalar(x, n, destination);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static float InvokeFakeA8(float* x, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) return FakeA8X86(x, n);
            if (Arm.Neon.IsNeonSupported) return FakeA8Neon(x, n);
            return FakeA8Scalar(x, n);
        }

        [BurstCompile(CompileSynchronously = true, FloatMode = FloatMode.Strict)]
        public static void InvokeSinkhorn4x4(float* logits, float* result)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported) { SinkhornX86(logits, result); return; }
            if (Arm.Neon.IsNeonSupported) { SinkhornNeon(logits, result); return; }
            SinkhornScalar(logits, result);
        }

        static v256 ExpX86(v256 x)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                x = X86.Avx.mm256_min_ps(
                    X86.Avx.mm256_max_ps(x, X86.Avx.mm256_set1_ps(-87.3f)),
                    X86.Avx.mm256_set1_ps(88.7f));
                v256 n = X86.Avx.mm256_round_ps(
                    X86.Avx.mm256_mul_ps(x, X86.Avx.mm256_set1_ps(1.44269504f)), 8);
                v256 r = X86.Fma.mm256_fnmadd_ps(n, X86.Avx.mm256_set1_ps(0.693359375f), x);
                r = X86.Fma.mm256_fnmadd_ps(n, X86.Avx.mm256_set1_ps(-2.12194440e-4f), r);
                v256 p = X86.Avx.mm256_set1_ps(1.9875691500e-4f);
                p = X86.Fma.mm256_fmadd_ps(p, r, X86.Avx.mm256_set1_ps(1.3981999507e-3f));
                p = X86.Fma.mm256_fmadd_ps(p, r, X86.Avx.mm256_set1_ps(8.3334519073e-3f));
                p = X86.Fma.mm256_fmadd_ps(p, r, X86.Avx.mm256_set1_ps(4.1665795894e-2f));
                p = X86.Fma.mm256_fmadd_ps(p, r, X86.Avx.mm256_set1_ps(1.6666665459e-1f));
                p = X86.Fma.mm256_fmadd_ps(p, r, X86.Avx.mm256_set1_ps(5.0000001201e-1f));
                v256 y = X86.Fma.mm256_fmadd_ps(
                    p,
                    X86.Avx.mm256_mul_ps(r, r),
                    X86.Avx.mm256_add_ps(r, X86.Avx.mm256_set1_ps(1f)));
                v256 scaled = X86.Avx.mm256_castsi256_ps(
                    X86.Avx2.mm256_slli_epi32(
                        X86.Avx2.mm256_add_epi32(X86.Avx.mm256_cvtps_epi32(n), new v256(127)), 23));
                return X86.Avx.mm256_mul_ps(y, scaled);
            }
            return default;
        }

        static v256 SigmoidX86(v256 x)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v256 one = X86.Avx.mm256_set1_ps(1f);
                return X86.Avx.mm256_div_ps(one, X86.Avx.mm256_add_ps(one, ExpX86(X86.Avx.mm256_sub_ps(X86.Avx.mm256_set1_ps(0f), x))));
            }
            return default;
        }

        static float Max8X86(v256 v)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v128 halves = X86.Sse.max_ps(
                    X86.Avx.mm256_castps256_ps128(v),
                    X86.Avx.mm256_extractf128_ps(v, 1));
                v128 pairs = X86.Sse.max_ps(halves, X86.Sse.shuffle_ps(halves, halves, 0x4E));
                v128 quad = X86.Sse.max_ps(pairs, X86.Sse.shuffle_ps(pairs, pairs, 0xB1));
                return X86.Sse.cvtss_f32(quad);
            }
            return 0f;
        }

        static float Sum256X86(v256 v)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v128 halves = X86.Sse.add_ps(
                    X86.Avx.mm256_castps256_ps128(v),
                    X86.Avx.mm256_extractf128_ps(v, 1));
                v128 pairs = X86.Sse.add_ps(halves, X86.Sse.shuffle_ps(halves, halves, 0x4E));
                v128 quad = X86.Sse.add_ps(pairs, X86.Sse.shuffle_ps(pairs, pairs, 0xB1));
                return X86.Sse.cvtss_f32(quad);
            }
            return 0f;
        }

        static float SumOfSquaresX86(float* x, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v256 s0 = X86.Avx.mm256_setzero_ps();
                v256 s1 = X86.Avx.mm256_setzero_ps();
                v256 s2 = X86.Avx.mm256_setzero_ps();
                v256 s3 = X86.Avx.mm256_setzero_ps();
                int i = 0;
                int bulk = n & ~31;
                for (; i < bulk; i += 32)
                {
                    v256 a0 = X86.Avx.mm256_loadu_ps(x + i);
                    v256 a1 = X86.Avx.mm256_loadu_ps(x + i + 8);
                    v256 a2 = X86.Avx.mm256_loadu_ps(x + i + 16);
                    v256 a3 = X86.Avx.mm256_loadu_ps(x + i + 24);
                    s0 = X86.Fma.mm256_fmadd_ps(a0, a0, s0);
                    s1 = X86.Fma.mm256_fmadd_ps(a1, a1, s1);
                    s2 = X86.Fma.mm256_fmadd_ps(a2, a2, s2);
                    s3 = X86.Fma.mm256_fmadd_ps(a3, a3, s3);
                }
                for (; i + 16 <= n; i += 16)
                {
                    v256 a = X86.Avx.mm256_loadu_ps(x + i);
                    v256 b = X86.Avx.mm256_loadu_ps(x + i + 8);
                    s0 = X86.Fma.mm256_fmadd_ps(a, a, s0);
                    s1 = X86.Fma.mm256_fmadd_ps(b, b, s1);
                }
                if (i + 8 <= n)
                {
                    v256 a = X86.Avx.mm256_loadu_ps(x + i);
                    s2 = X86.Fma.mm256_fmadd_ps(a, a, s2);
                    i += 8;
                }
                float tail = 0f;
                for (; i < n; i++) tail = ((x[i]) * (x[i]) + (tail));
                return Sum256X86(X86.Avx.mm256_add_ps(X86.Avx.mm256_add_ps(s0, s1), X86.Avx.mm256_add_ps(s2, s3))) + tail;
            }
            return 0f;
        }

        static float DotX86(float* a, float* b, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v256 s0 = X86.Avx.mm256_setzero_ps();
                v256 s1 = X86.Avx.mm256_setzero_ps();
                v256 s2 = X86.Avx.mm256_setzero_ps();
                v256 s3 = X86.Avx.mm256_setzero_ps();
                int i = 0;
                int bulk = n & ~31;
                for (; i < bulk; i += 32)
                {
                    s0 = X86.Fma.mm256_fmadd_ps(X86.Avx.mm256_loadu_ps(a + i), X86.Avx.mm256_loadu_ps(b + i), s0);
                    s1 = X86.Fma.mm256_fmadd_ps(X86.Avx.mm256_loadu_ps(a + i + 8), X86.Avx.mm256_loadu_ps(b + i + 8), s1);
                    s2 = X86.Fma.mm256_fmadd_ps(X86.Avx.mm256_loadu_ps(a + i + 16), X86.Avx.mm256_loadu_ps(b + i + 16), s2);
                    s3 = X86.Fma.mm256_fmadd_ps(X86.Avx.mm256_loadu_ps(a + i + 24), X86.Avx.mm256_loadu_ps(b + i + 24), s3);
                }
                for (; i + 16 <= n; i += 16)
                {
                    s0 = X86.Fma.mm256_fmadd_ps(X86.Avx.mm256_loadu_ps(a + i), X86.Avx.mm256_loadu_ps(b + i), s0);
                    s1 = X86.Fma.mm256_fmadd_ps(X86.Avx.mm256_loadu_ps(a + i + 8), X86.Avx.mm256_loadu_ps(b + i + 8), s1);
                }
                if (i + 8 <= n)
                {
                    s2 = X86.Fma.mm256_fmadd_ps(X86.Avx.mm256_loadu_ps(a + i), X86.Avx.mm256_loadu_ps(b + i), s2);
                    i += 8;
                }
                float tail = 0f;
                for (; i < n; i++) tail = ((a[i]) * (b[i]) + (tail));
                return Sum256X86(X86.Avx.mm256_add_ps(X86.Avx.mm256_add_ps(s0, s1), X86.Avx.mm256_add_ps(s2, s3))) + tail;
            }
            return 0f;
        }

        static float InverseRmsX86(float* x, int n)
        {
            return 1f / MathF.Sqrt(SumOfSquaresX86(x, n) / n + RmsEpsilon);
        }

        static float AbsMaxX86(float* x, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v256 sign = X86.Avx.mm256_set1_ps(-0.0f);
                v256 peak = X86.Avx.mm256_setzero_ps();
                int i = 0;
                for (; i + 8 <= n; i += 8)
                    peak = X86.Avx.mm256_max_ps(peak, X86.Avx.mm256_andnot_ps(sign, X86.Avx.mm256_loadu_ps(x + i)));
                float best = Max8X86(peak);
                for (; i < n; i++) best = MathF.Max(best, MathF.Abs(x[i]));
                return best;
            }
            return 0f;
        }

        static void RoundTripX86(float* x, int n, float inverse, float scale)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v256 inv = X86.Avx.mm256_set1_ps(inverse);
                v256 sc = X86.Avx.mm256_set1_ps(scale);
                v256 low = X86.Avx.mm256_set1_ps(-128f);
                v256 high = X86.Avx.mm256_set1_ps(127f);
                int i = 0;
                for (; i + 8 <= n; i += 8)
                {
                    v256 q = X86.Avx.mm256_round_ps(X86.Avx.mm256_mul_ps(X86.Avx.mm256_loadu_ps(x + i), inv), 8);
                    X86.Avx.mm256_storeu_ps(x + i, X86.Avx.mm256_mul_ps(X86.Avx.mm256_min_ps(X86.Avx.mm256_max_ps(q, low), high), sc));
                }
                for (; i < n; i++) x[i] = MathF.Min(MathF.Max(RoundEven(x[i] * inverse), -128f), 127f) * scale;
            }
        }

        static float FoldPeakX86(v256 peak)
        {
            return Max8X86(peak);
        }

        static void FinishFakeA8X86(float* x, int n, float peak)
        {
            float scale = peak > 0f ? peak / 127f : 1f;
            RoundTripX86(x, n, 1f / scale, scale);
        }

        static void RmsUnitX86(float* x, int n, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                float scalarInv = InverseRmsX86(x, n);
                v256 inverse = X86.Avx.mm256_set1_ps(scalarInv);
                int i = 0;
                for (; i + 8 <= n; i += 8)
                    X86.Avx.mm256_storeu_ps(destination + i, X86.Avx.mm256_mul_ps(X86.Avx.mm256_loadu_ps(x + i), inverse));
                for (; i < n; i++) destination[i] = x[i] * scalarInv;
            }
        }

        static void ZeroCenteredRmsX86(float* x, float* scale, int n, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                float scalarInv = InverseRmsX86(x, n);
                v256 inverse = X86.Avx.mm256_set1_ps(scalarInv);
                v256 one = X86.Avx.mm256_set1_ps(1f);
                int i = 0;
                for (; i + 8 <= n; i += 8)
                    X86.Avx.mm256_storeu_ps(destination + i, X86.Avx.mm256_mul_ps(X86.Avx.mm256_mul_ps(X86.Avx.mm256_add_ps(one, X86.Avx.mm256_loadu_ps(scale + i)), X86.Avx.mm256_loadu_ps(x + i)), inverse));
                for (; i < n; i++) destination[i] = (1f + scale[i]) * x[i] * scalarInv;
            }
        }

        static void RmsFakeA8X86(float* x, int n, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                float scalarInv = InverseRmsX86(x, n);
                v256 inverse = X86.Avx.mm256_set1_ps(scalarInv);
                v256 sign = X86.Avx.mm256_set1_ps(-0.0f);
                v256 peak = X86.Avx.mm256_setzero_ps();
                int i = 0;
                for (; i + 8 <= n; i += 8)
                {
                    v256 v = X86.Avx.mm256_mul_ps(X86.Avx.mm256_loadu_ps(x + i), inverse);
                    X86.Avx.mm256_storeu_ps(destination + i, v);
                    peak = X86.Avx.mm256_max_ps(peak, X86.Avx.mm256_andnot_ps(sign, v));
                }
                float folded = FoldPeakX86(peak);
                for (; i < n; i++)
                {
                    float v = x[i] * scalarInv;
                    destination[i] = v;
                    folded = MathF.Max(folded, MathF.Abs(v));
                }
                FinishFakeA8X86(destination, n, folded);
            }
        }

        static void CenteredRmsFakeA8X86(float* x, float* scale, int n, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                float scalarInv = InverseRmsX86(x, n);
                v256 inverse = X86.Avx.mm256_set1_ps(scalarInv);
                v256 one = X86.Avx.mm256_set1_ps(1f);
                v256 sign = X86.Avx.mm256_set1_ps(-0.0f);
                v256 peak = X86.Avx.mm256_setzero_ps();
                int i = 0;
                for (; i + 8 <= n; i += 8)
                {
                    v256 v = X86.Avx.mm256_mul_ps(X86.Avx.mm256_mul_ps(X86.Avx.mm256_add_ps(one, X86.Avx.mm256_loadu_ps(scale + i)), X86.Avx.mm256_loadu_ps(x + i)), inverse);
                    X86.Avx.mm256_storeu_ps(destination + i, v);
                    peak = X86.Avx.mm256_max_ps(peak, X86.Avx.mm256_andnot_ps(sign, v));
                }
                float folded = FoldPeakX86(peak);
                for (; i < n; i++)
                {
                    float v = (1f + scale[i]) * x[i] * scalarInv;
                    destination[i] = v;
                    folded = MathF.Max(folded, MathF.Abs(v));
                }
                FinishFakeA8X86(destination, n, folded);
            }
        }

        static void GateFakeA8X86(float* x, float* gate, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v256 sign = X86.Avx.mm256_set1_ps(-0.0f);
                v256 peak = X86.Avx.mm256_setzero_ps();
                int i = 0;
                for (; i + 8 <= n; i += 8)
                {
                    v256 v = X86.Avx.mm256_mul_ps(X86.Avx.mm256_loadu_ps(x + i), SigmoidX86(X86.Avx.mm256_loadu_ps(gate + i)));
                    X86.Avx.mm256_storeu_ps(x + i, v);
                    peak = X86.Avx.mm256_max_ps(peak, X86.Avx.mm256_andnot_ps(sign, v));
                }
                float folded = FoldPeakX86(peak);
                for (; i < n; i++)
                {
                    float v = x[i] / (1f + MathF.Exp(-gate[i]));
                    x[i] = v;
                    folded = MathF.Max(folded, MathF.Abs(v));
                }
                FinishFakeA8X86(x, n, folded);
            }
        }

        static void PostNormAddX86(float* residual, float* x, float* scale, float gate, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                float scalarInv = InverseRmsX86(x, n);
                v256 inverse = X86.Avx.mm256_set1_ps(scalarInv);
                v256 one = X86.Avx.mm256_set1_ps(1f);
                v256 g = X86.Avx.mm256_set1_ps(gate);
                int i = 0;
                for (; i + 8 <= n; i += 8)
                    X86.Avx.mm256_storeu_ps(residual + i, X86.Fma.mm256_fmadd_ps(g,
                        X86.Avx.mm256_mul_ps(X86.Avx.mm256_mul_ps(X86.Avx.mm256_add_ps(one, X86.Avx.mm256_loadu_ps(scale + i)), X86.Avx.mm256_loadu_ps(x + i)), inverse),
                        X86.Avx.mm256_loadu_ps(residual + i)));
                for (; i < n; i++) residual[i] += gate * (1f + scale[i]) * x[i] * scalarInv;
            }
        }

        static void RopeX86(float* x, int heads, int headDim, float* cos, float* sin)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                int half = headDim / 2;
                for (int h = 0; h < heads; h++)
                {
                    float* lo = x + h * headDim;
                    float* hi = lo + half;
                    for (int i = 0; i < half; i += 8)
                    {
                        v256 c = X86.Avx.mm256_loadu_ps(cos + i);
                        v256 s = X86.Avx.mm256_loadu_ps(sin + i);
                        v256 a = X86.Avx.mm256_loadu_ps(lo + i);
                        v256 b = X86.Avx.mm256_loadu_ps(hi + i);
                        X86.Avx.mm256_storeu_ps(lo + i, X86.Fma.mm256_fnmadd_ps(b, s, X86.Avx.mm256_mul_ps(a, c)));
                        X86.Avx.mm256_storeu_ps(hi + i, X86.Fma.mm256_fmadd_ps(a, s, X86.Avx.mm256_mul_ps(b, c)));
                    }
                }
            }
        }

        static void Mix4X86(float* s, int dim, float w0, float w1, float w2, float w3, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v256 v0 = X86.Avx.mm256_set1_ps(w0);
                v256 v1 = X86.Avx.mm256_set1_ps(w1);
                v256 v2 = X86.Avx.mm256_set1_ps(w2);
                v256 v3 = X86.Avx.mm256_set1_ps(w3);
                for (int c = 0; c < dim; c += 8)
                {
                    v256 acc = X86.Avx.mm256_mul_ps(v0, X86.Avx.mm256_loadu_ps(s + c));
                    acc = X86.Fma.mm256_fmadd_ps(v1, X86.Avx.mm256_loadu_ps(s + dim + c), acc);
                    acc = X86.Fma.mm256_fmadd_ps(v2, X86.Avx.mm256_loadu_ps(s + 2 * dim + c), acc);
                    acc = X86.Fma.mm256_fmadd_ps(v3, X86.Avx.mm256_loadu_ps(s + 3 * dim + c), acc);
                    X86.Avx.mm256_storeu_ps(destination + c, acc);
                }
            }
        }

        static void Combine4X86(float* s, int dim, float w0, float w1, float w2, float w3, float* y, float post, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v256 v0 = X86.Avx.mm256_set1_ps(w0);
                v256 v1 = X86.Avx.mm256_set1_ps(w1);
                v256 v2 = X86.Avx.mm256_set1_ps(w2);
                v256 v3 = X86.Avx.mm256_set1_ps(w3);
                v256 vp = X86.Avx.mm256_set1_ps(post);
                for (int c = 0; c < dim; c += 8)
                {
                    v256 acc = X86.Avx.mm256_mul_ps(vp, X86.Avx.mm256_loadu_ps(y + c));
                    acc = X86.Fma.mm256_fmadd_ps(v0, X86.Avx.mm256_loadu_ps(s + c), acc);
                    acc = X86.Fma.mm256_fmadd_ps(v1, X86.Avx.mm256_loadu_ps(s + dim + c), acc);
                    acc = X86.Fma.mm256_fmadd_ps(v2, X86.Avx.mm256_loadu_ps(s + 2 * dim + c), acc);
                    acc = X86.Fma.mm256_fmadd_ps(v3, X86.Avx.mm256_loadu_ps(s + 3 * dim + c), acc);
                    X86.Avx.mm256_storeu_ps(destination + c, acc);
                }
            }
        }

        static void CombineDiff4X86(float* s, int dim, float w0, float w1, float w2, float w3, float* x, float* u, float post, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v256 v0 = X86.Avx.mm256_set1_ps(w0);
                v256 v1 = X86.Avx.mm256_set1_ps(w1);
                v256 v2 = X86.Avx.mm256_set1_ps(w2);
                v256 v3 = X86.Avx.mm256_set1_ps(w3);
                v256 vp = X86.Avx.mm256_set1_ps(post);
                for (int c = 0; c < dim; c += 8)
                {
                    v256 acc = X86.Avx.mm256_mul_ps(vp, X86.Avx.mm256_sub_ps(X86.Avx.mm256_loadu_ps(x + c), X86.Avx.mm256_loadu_ps(u + c)));
                    acc = X86.Fma.mm256_fmadd_ps(v0, X86.Avx.mm256_loadu_ps(s + c), acc);
                    acc = X86.Fma.mm256_fmadd_ps(v1, X86.Avx.mm256_loadu_ps(s + dim + c), acc);
                    acc = X86.Fma.mm256_fmadd_ps(v2, X86.Avx.mm256_loadu_ps(s + 2 * dim + c), acc);
                    acc = X86.Fma.mm256_fmadd_ps(v3, X86.Avx.mm256_loadu_ps(s + 3 * dim + c), acc);
                    X86.Avx.mm256_storeu_ps(destination + c, acc);
                }
            }
        }

        static void Taps3X86(float* taps, int width, float* current, float* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                for (int c = 0; c < width; c += 8)
                {
                    v256 acc = X86.Avx.mm256_mul_ps(X86.Avx.mm256_loadu_ps(taps + c), X86.Avx.mm256_loadu_ps(current + c));
                    acc = X86.Fma.mm256_fmadd_ps(X86.Avx.mm256_loadu_ps(taps + width + c), X86.Avx.mm256_loadu_ps(current + c - width), acc);
                    acc = X86.Fma.mm256_fmadd_ps(X86.Avx.mm256_loadu_ps(taps + 2 * width + c), X86.Avx.mm256_loadu_ps(current + c - 2 * width), acc);
                    X86.Avx.mm256_storeu_ps(destination + c, acc);
                }
            }
        }

        static void MultiplyAccumulateX86(float* destination, float* a, float* b, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                int i = 0;
                for (; i + 8 <= n; i += 8)
                    X86.Avx.mm256_storeu_ps(destination + i, X86.Fma.mm256_fmadd_ps(X86.Avx.mm256_loadu_ps(a + i), X86.Avx.mm256_loadu_ps(b + i), X86.Avx.mm256_loadu_ps(destination + i)));
                for (; i < n; i++) destination[i] += a[i] * b[i];
            }
        }

        static void ScaleAddX86(float* destination, float scale, float* x, float xScale, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v256 s = X86.Avx.mm256_set1_ps(scale);
                v256 xs = X86.Avx.mm256_set1_ps(xScale);
                int i = 0;
                for (; i + 8 <= n; i += 8)
                    X86.Avx.mm256_storeu_ps(destination + i, X86.Fma.mm256_fmadd_ps(xs, X86.Avx.mm256_loadu_ps(x + i), X86.Avx.mm256_mul_ps(s, X86.Avx.mm256_loadu_ps(destination + i))));
                for (; i < n; i++) destination[i] = scale * destination[i] + xScale * x[i];
            }
        }

        static void AddScaledX86(float* destination, float* x, float scale, int n)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                v256 s = X86.Avx.mm256_set1_ps(scale);
                int i = 0;
                for (; i + 8 <= n; i += 8)
                    X86.Avx.mm256_storeu_ps(destination + i, X86.Fma.mm256_fmadd_ps(s, X86.Avx.mm256_loadu_ps(x + i), X86.Avx.mm256_loadu_ps(destination + i)));
                for (; i < n; i++) destination[i] += scale * x[i];
            }
        }

        static float QuantizeInt8X86(float* x, int n, sbyte* destination)
        {
            if (X86.Avx2.IsAvx2Supported && X86.Fma.IsFmaSupported)
            {
                float peak = AbsMaxX86(x, n);
                float scale = peak > 0f ? peak / 127f : 1f;
                float inverse = 1f / scale;
                v256 inv = X86.Avx.mm256_set1_ps(inverse);
                int i = 0;
                for (; i + 8 <= n; i += 8)
                {
                    v256 q = X86.Avx.mm256_cvtps_epi32(X86.Avx.mm256_mul_ps(X86.Avx.mm256_loadu_ps(x + i), inv));
                    v128 packed = X86.Sse2.packs_epi32(
                        X86.Avx.mm256_castsi256_si128(q),
                        X86.Avx.mm256_extractf128_si256(q, 1));
                    packed = X86.Sse2.packs_epi16(packed, packed);
                    *(long*)(destination + i) = X86.Sse2.cvtsi128_si64(packed);
                }
                for (; i < n; i++) destination[i] = (sbyte)MathF.Min(MathF.Max(RoundEven(x[i] * inverse), -128f), 127f);
                return scale;
            }
            return 0f;
        }

        static float FakeA8X86(float* x, int n)
        {
            float peak = AbsMaxX86(x, n);
            float scale = peak > 0f ? peak / 127f : 1f;
            RoundTripX86(x, n, 1f / scale, scale);
            return scale;
        }

        static void SinkhornX86(float* logits, float* result)
        {
            if (!X86.Sse2.IsSse2Supported) return;
            float* scratch = stackalloc float[4];
            for (int r = 0; r < 4; r++)
            {
                v128 row = X86.Sse.loadu_ps(logits + r * 4);
                X86.Sse.storeu_ps(scratch, row);
                float shift = MathF.Max(MathF.Max(scratch[0], scratch[1]), MathF.Max(scratch[2], scratch[3]));
                X86.Sse.storeu_ps(scratch, X86.Sse.sub_ps(row, X86.Sse.set1_ps(shift)));
                for (int c = 0; c < 4; c++) result[r * 4 + c] = MathF.Exp(scratch[c]);
            }
            for (int iteration = 0; iteration < 20; iteration++)
            {
                NormRow4X86(result);
                NormRow4X86(result + 4);
                NormRow4X86(result + 8);
                NormRow4X86(result + 12);
                v128 a0 = X86.Sse.loadu_ps(result);
                v128 a1 = X86.Sse.loadu_ps(result + 4);
                v128 a2 = X86.Sse.loadu_ps(result + 8);
                v128 a3 = X86.Sse.loadu_ps(result + 12);
                v128 total = X86.Sse.add_ps(X86.Sse.add_ps(X86.Sse.add_ps(a0, a1), a2), a3);
                X86.Sse.storeu_ps(scratch, total);
                if (scratch[0] > 0f && scratch[1] > 0f && scratch[2] > 0f && scratch[3] > 0f)
                {
                    X86.Sse.storeu_ps(result, X86.Sse.div_ps(a0, total));
                    X86.Sse.storeu_ps(result + 4, X86.Sse.div_ps(a1, total));
                    X86.Sse.storeu_ps(result + 8, X86.Sse.div_ps(a2, total));
                    X86.Sse.storeu_ps(result + 12, X86.Sse.div_ps(a3, total));
                }
                else
                {
                    for (int c = 0; c < 4; c++)
                    {
                        float sum = result[c] + result[4 + c] + result[8 + c] + result[12 + c];
                        if (sum > 0f) for (int rr = 0; rr < 4; rr++) result[rr * 4 + c] /= sum;
                    }
                }
            }
        }

        static void NormRow4X86(float* row)
        {
            if (!X86.Sse2.IsSse2Supported) return;
            v128 v = X86.Sse.loadu_ps(row);
            float* lanes = stackalloc float[4];
            X86.Sse.storeu_ps(lanes, v);
            X86.Sse.storeu_ps(row, X86.Sse.div_ps(v, X86.Sse.set1_ps(lanes[0] + lanes[1] + lanes[2] + lanes[3])));
        }

        static v128 ExpNeon(v128 x)
        {
            if (!Arm.Neon.IsNeonSupported) return x;
            x = Arm.Neon.vminq_f32(
                Arm.Neon.vmaxq_f32(x, Arm.Neon.vdupq_n_f32(-87.3f)),
                Arm.Neon.vdupq_n_f32(88.7f));
            v128 n = Arm.Neon.vrndnq_f32(Arm.Neon.vmulq_f32(x, Arm.Neon.vdupq_n_f32(1.44269504f)));
            v128 r = Arm.Neon.vfmaq_f32(x, n, Arm.Neon.vdupq_n_f32(-0.693359375f));
            r = Arm.Neon.vfmaq_f32(r, n, Arm.Neon.vdupq_n_f32(2.12194440e-4f));
            v128 p = Arm.Neon.vdupq_n_f32(1.9875691500e-4f);
            p = Arm.Neon.vfmaq_f32(p, Arm.Neon.vdupq_n_f32(1.3981999507e-3f), r);
            p = Arm.Neon.vfmaq_f32(p, Arm.Neon.vdupq_n_f32(8.3334519073e-3f), r);
            p = Arm.Neon.vfmaq_f32(p, Arm.Neon.vdupq_n_f32(4.1665795894e-2f), r);
            p = Arm.Neon.vfmaq_f32(p, Arm.Neon.vdupq_n_f32(1.6666665459e-1f), r);
            p = Arm.Neon.vfmaq_f32(p, Arm.Neon.vdupq_n_f32(5.0000001201e-1f), r);
            v128 y = Arm.Neon.vfmaq_f32(
                p,
                Arm.Neon.vaddq_f32(r, Arm.Neon.vdupq_n_f32(1f)),
                Arm.Neon.vmulq_f32(r, r));
            v128 bits = Arm.Neon.vshlq_n_u32(
                Arm.Neon.vaddq_u32(
                    Arm.Neon.vcvtnq_u32_f32(n),
                    Arm.Neon.vdupq_n_u32(127u)), 23);
            uint* spill = stackalloc uint[4];
            Arm.Neon.vst1q_u32(spill, bits);
            v128 scale = Arm.Neon.vld1q_f32((float*)spill);
            return Arm.Neon.vmulq_f32(y, scale);
        }

        static v128 SigmoidNeon(v128 x)
        {
            if (!Arm.Neon.IsNeonSupported) return x;
            return Arm.Neon.vdivq_f32(Arm.Neon.vdupq_n_f32(1f), Arm.Neon.vaddq_f32(Arm.Neon.vdupq_n_f32(1f), ExpNeon(Arm.Neon.vnegq_f32(x))));
        }

        static float HorizontalSumNeon(v128 v)
        {
            if (!Arm.Neon.IsNeonSupported) return 0f;
            v128 pairs = Arm.Neon.vpaddq_f32(v, v);
            v128 quad = Arm.Neon.vpaddq_f32(pairs, pairs);
            return Arm.Neon.vgetq_lane_f32(quad, 0);
        }

        static float SumOfSquaresNeon(float* x, int n)
        {
            if (!Arm.Neon.IsNeonSupported) return 0f;
            v128 s0 = Arm.Neon.vdupq_n_f32(0f);
            v128 s1 = Arm.Neon.vdupq_n_f32(0f);
            int i = 0;
            for (; i + 8 <= n; i += 8)
            {
                v128 a = Arm.Neon.vld1q_f32(x + i);
                v128 b = Arm.Neon.vld1q_f32(x + i + 4);
                s0 = Arm.Neon.vfmaq_f32(s0, a, a);
                s1 = Arm.Neon.vfmaq_f32(s1, b, b);
            }
            float tail = 0f;
            for (; i < n; i++) tail += x[i] * x[i];
            return HorizontalSumNeon(Arm.Neon.vaddq_f32(s0, s1)) + tail;
        }

        static float DotNeon(float* a, float* b, int n)
        {
            if (!Arm.Neon.IsNeonSupported) return 0f;
            v128 s0 = Arm.Neon.vdupq_n_f32(0f);
            v128 s1 = Arm.Neon.vdupq_n_f32(0f);
            int i = 0;
            for (; i + 8 <= n; i += 8)
            {
                s0 = Arm.Neon.vfmaq_f32(s0, Arm.Neon.vld1q_f32(a + i), Arm.Neon.vld1q_f32(b + i));
                s1 = Arm.Neon.vfmaq_f32(s1, Arm.Neon.vld1q_f32(a + i + 4), Arm.Neon.vld1q_f32(b + i + 4));
            }
            float tail = 0f;
            for (; i < n; i++) tail += a[i] * b[i];
            return HorizontalSumNeon(Arm.Neon.vaddq_f32(s0, s1)) + tail;
        }

        static float InverseRmsNeon(float* x, int n)
        {
            return 1f / MathF.Sqrt(SumOfSquaresNeon(x, n) / n + RmsEpsilon);
        }

        static void RmsUnitNeon(float* x, int n, float* destination)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            float scalarInv = InverseRmsNeon(x, n);
            v128 inverse = Arm.Neon.vdupq_n_f32(scalarInv);
            int i = 0;
            for (; i + 4 <= n; i += 4)
                Arm.Neon.vst1q_f32(destination + i, Arm.Neon.vmulq_f32(Arm.Neon.vld1q_f32(x + i), inverse));
            for (; i < n; i++) destination[i] = x[i] * scalarInv;
        }

        static void ZeroCenteredRmsNeon(float* x, float* scale, int n, float* destination)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            float scalarInv = InverseRmsNeon(x, n);
            v128 inverse = Arm.Neon.vdupq_n_f32(scalarInv);
            v128 one = Arm.Neon.vdupq_n_f32(1f);
            int i = 0;
            for (; i + 4 <= n; i += 4)
                Arm.Neon.vst1q_f32(destination + i, Arm.Neon.vmulq_f32(Arm.Neon.vmulq_f32(Arm.Neon.vaddq_f32(one, Arm.Neon.vld1q_f32(scale + i)), Arm.Neon.vld1q_f32(x + i)), inverse));
            for (; i < n; i++) destination[i] = (1f + scale[i]) * x[i] * scalarInv;
        }

        static float AbsMaxNeon(float* x, int n)
        {
            if (!Arm.Neon.IsNeonSupported) return 0f;
            v128 peak = Arm.Neon.vdupq_n_f32(0f);
            int i = 0;
            for (; i + 4 <= n; i += 4)
                peak = Arm.Neon.vmaxq_f32(peak, Arm.Neon.vabsq_f32(Arm.Neon.vld1q_f32(x + i)));
            float best = Arm.Neon.vmaxvq_f32(peak);
            for (; i < n; i++) best = MathF.Max(best, MathF.Abs(x[i]));
            return best;
        }

        static void RoundTripNeon(float* x, int n, float inverse, float scale)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            v128 inv = Arm.Neon.vdupq_n_f32(inverse);
            v128 sc = Arm.Neon.vdupq_n_f32(scale);
            v128 low = Arm.Neon.vdupq_n_f32(-128f);
            v128 high = Arm.Neon.vdupq_n_f32(127f);
            int i = 0;
            for (; i + 4 <= n; i += 4)
            {
                v128 q = Arm.Neon.vrndnq_f32(Arm.Neon.vmulq_f32(Arm.Neon.vld1q_f32(x + i), inv));
                Arm.Neon.vst1q_f32(x + i, Arm.Neon.vmulq_f32(Arm.Neon.vminq_f32(Arm.Neon.vmaxq_f32(q, low), high), sc));
            }
            for (; i < n; i++) x[i] = MathF.Min(MathF.Max(RoundEven(x[i] * inverse), -128f), 127f) * scale;
        }

        static void FinishFakeA8Neon(float* x, int n, float peak)
        {
            float scale = peak > 0f ? peak / 127f : 1f;
            RoundTripNeon(x, n, 1f / scale, scale);
        }

        static void RmsFakeA8Neon(float* x, int n, float* destination)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            float scalarInv = InverseRmsNeon(x, n);
            v128 inverse = Arm.Neon.vdupq_n_f32(scalarInv);
            v128 peak = Arm.Neon.vdupq_n_f32(0f);
            int i = 0;
            for (; i + 4 <= n; i += 4)
            {
                v128 v = Arm.Neon.vmulq_f32(Arm.Neon.vld1q_f32(x + i), inverse);
                Arm.Neon.vst1q_f32(destination + i, v);
                peak = Arm.Neon.vmaxq_f32(peak, Arm.Neon.vabsq_f32(v));
            }
            float folded = Arm.Neon.vmaxvq_f32(peak);
            for (; i < n; i++)
            {
                float v = x[i] * scalarInv;
                destination[i] = v;
                folded = MathF.Max(folded, MathF.Abs(v));
            }
            FinishFakeA8Neon(destination, n, folded);
        }

        static void CenteredRmsFakeA8Neon(float* x, float* scale, int n, float* destination)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            float scalarInv = InverseRmsNeon(x, n);
            v128 inverse = Arm.Neon.vdupq_n_f32(scalarInv);
            v128 one = Arm.Neon.vdupq_n_f32(1f);
            v128 peak = Arm.Neon.vdupq_n_f32(0f);
            int i = 0;
            for (; i + 4 <= n; i += 4)
            {
                v128 v = Arm.Neon.vmulq_f32(Arm.Neon.vmulq_f32(Arm.Neon.vaddq_f32(one, Arm.Neon.vld1q_f32(scale + i)), Arm.Neon.vld1q_f32(x + i)), inverse);
                Arm.Neon.vst1q_f32(destination + i, v);
                peak = Arm.Neon.vmaxq_f32(peak, Arm.Neon.vabsq_f32(v));
            }
            float folded = Arm.Neon.vmaxvq_f32(peak);
            for (; i < n; i++)
            {
                float v = (1f + scale[i]) * x[i] * scalarInv;
                destination[i] = v;
                folded = MathF.Max(folded, MathF.Abs(v));
            }
            FinishFakeA8Neon(destination, n, folded);
        }

        static void GateFakeA8Neon(float* x, float* gate, int n)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            v128 peak = Arm.Neon.vdupq_n_f32(0f);
            int i = 0;
            for (; i + 4 <= n; i += 4)
            {
                v128 v = Arm.Neon.vmulq_f32(Arm.Neon.vld1q_f32(x + i), SigmoidNeon(Arm.Neon.vld1q_f32(gate + i)));
                Arm.Neon.vst1q_f32(x + i, v);
                peak = Arm.Neon.vmaxq_f32(peak, Arm.Neon.vabsq_f32(v));
            }
            float folded = Arm.Neon.vmaxvq_f32(peak);
            for (; i < n; i++)
            {
                float v = x[i] / (1f + MathF.Exp(-gate[i]));
                x[i] = v;
                folded = MathF.Max(folded, MathF.Abs(v));
            }
            FinishFakeA8Neon(x, n, folded);
        }

        static void PostNormAddNeon(float* residual, float* x, float* scale, float gate, int n)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            float scalarInv = InverseRmsNeon(x, n);
            v128 inverse = Arm.Neon.vdupq_n_f32(scalarInv);
            v128 one = Arm.Neon.vdupq_n_f32(1f);
            v128 g = Arm.Neon.vdupq_n_f32(gate);
            int i = 0;
            for (; i + 4 <= n; i += 4)
                Arm.Neon.vst1q_f32(residual + i, Arm.Neon.vfmaq_f32(Arm.Neon.vld1q_f32(residual + i), g,
                    Arm.Neon.vmulq_f32(Arm.Neon.vmulq_f32(Arm.Neon.vaddq_f32(one, Arm.Neon.vld1q_f32(scale + i)), Arm.Neon.vld1q_f32(x + i)), inverse)));
            for (; i < n; i++) residual[i] += gate * (1f + scale[i]) * x[i] * scalarInv;
        }

        static void RopeNeon(float* x, int heads, int headDim, float* cos, float* sin)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            int half = headDim / 2;
            for (int h = 0; h < heads; h++)
            {
                float* lo = x + h * headDim;
                float* hi = lo + half;
                for (int i = 0; i < half; i += 4)
                {
                    v128 c = Arm.Neon.vld1q_f32(cos + i);
                    v128 s = Arm.Neon.vld1q_f32(sin + i);
                    v128 a = Arm.Neon.vld1q_f32(lo + i);
                    v128 b = Arm.Neon.vld1q_f32(hi + i);
                    Arm.Neon.vst1q_f32(lo + i, Arm.Neon.vfmaq_f32(Arm.Neon.vmulq_f32(a, c), b, Arm.Neon.vnegq_f32(s)));
                    Arm.Neon.vst1q_f32(hi + i, Arm.Neon.vfmaq_f32(Arm.Neon.vmulq_f32(b, c), s, a));
                }
            }
        }

        static void Mix4Neon(float* s, int dim, float w0, float w1, float w2, float w3, float* destination)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            v128 v0 = Arm.Neon.vdupq_n_f32(w0);
            v128 v1 = Arm.Neon.vdupq_n_f32(w1);
            v128 v2 = Arm.Neon.vdupq_n_f32(w2);
            v128 v3 = Arm.Neon.vdupq_n_f32(w3);
            for (int c = 0; c < dim; c += 4)
            {
                v128 acc = Arm.Neon.vmulq_f32(v0, Arm.Neon.vld1q_f32(s + c));
                acc = Arm.Neon.vfmaq_f32(acc, v1, Arm.Neon.vld1q_f32(s + dim + c));
                acc = Arm.Neon.vfmaq_f32(acc, v2, Arm.Neon.vld1q_f32(s + 2 * dim + c));
                acc = Arm.Neon.vfmaq_f32(acc, v3, Arm.Neon.vld1q_f32(s + 3 * dim + c));
                Arm.Neon.vst1q_f32(destination + c, acc);
            }
        }

        static void Combine4Neon(float* s, int dim, float w0, float w1, float w2, float w3, float* y, float post, float* destination)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            v128 v0 = Arm.Neon.vdupq_n_f32(w0);
            v128 v1 = Arm.Neon.vdupq_n_f32(w1);
            v128 v2 = Arm.Neon.vdupq_n_f32(w2);
            v128 v3 = Arm.Neon.vdupq_n_f32(w3);
            v128 vp = Arm.Neon.vdupq_n_f32(post);
            for (int c = 0; c < dim; c += 4)
            {
                v128 acc = Arm.Neon.vmulq_f32(vp, Arm.Neon.vld1q_f32(y + c));
                acc = Arm.Neon.vfmaq_f32(acc, v0, Arm.Neon.vld1q_f32(s + c));
                acc = Arm.Neon.vfmaq_f32(acc, v1, Arm.Neon.vld1q_f32(s + dim + c));
                acc = Arm.Neon.vfmaq_f32(acc, v2, Arm.Neon.vld1q_f32(s + 2 * dim + c));
                acc = Arm.Neon.vfmaq_f32(acc, v3, Arm.Neon.vld1q_f32(s + 3 * dim + c));
                Arm.Neon.vst1q_f32(destination + c, acc);
            }
        }

        static void CombineDiff4Neon(float* s, int dim, float w0, float w1, float w2, float w3, float* x, float* u, float post, float* destination)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            v128 v0 = Arm.Neon.vdupq_n_f32(w0);
            v128 v1 = Arm.Neon.vdupq_n_f32(w1);
            v128 v2 = Arm.Neon.vdupq_n_f32(w2);
            v128 v3 = Arm.Neon.vdupq_n_f32(w3);
            v128 vp = Arm.Neon.vdupq_n_f32(post);
            for (int c = 0; c < dim; c += 4)
            {
                v128 acc = Arm.Neon.vmulq_f32(vp, Arm.Neon.vsubq_f32(Arm.Neon.vld1q_f32(x + c), Arm.Neon.vld1q_f32(u + c)));
                acc = Arm.Neon.vfmaq_f32(acc, v0, Arm.Neon.vld1q_f32(s + c));
                acc = Arm.Neon.vfmaq_f32(acc, v1, Arm.Neon.vld1q_f32(s + dim + c));
                acc = Arm.Neon.vfmaq_f32(acc, v2, Arm.Neon.vld1q_f32(s + 2 * dim + c));
                acc = Arm.Neon.vfmaq_f32(acc, v3, Arm.Neon.vld1q_f32(s + 3 * dim + c));
                Arm.Neon.vst1q_f32(destination + c, acc);
            }
        }

        static void Taps3Neon(float* taps, int width, float* current, float* destination)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            for (int c = 0; c < width; c += 4)
            {
                v128 acc = Arm.Neon.vmulq_f32(Arm.Neon.vld1q_f32(taps + c), Arm.Neon.vld1q_f32(current + c));
                acc = Arm.Neon.vfmaq_f32(acc, Arm.Neon.vld1q_f32(taps + width + c), Arm.Neon.vld1q_f32(current + c - width));
                acc = Arm.Neon.vfmaq_f32(acc, Arm.Neon.vld1q_f32(taps + 2 * width + c), Arm.Neon.vld1q_f32(current + c - 2 * width));
                Arm.Neon.vst1q_f32(destination + c, acc);
            }
        }

        static void MultiplyAccumulateNeon(float* destination, float* a, float* b, int n)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            int i = 0;
            for (; i + 4 <= n; i += 4)
                Arm.Neon.vst1q_f32(destination + i, Arm.Neon.vfmaq_f32(Arm.Neon.vld1q_f32(destination + i), Arm.Neon.vld1q_f32(a + i), Arm.Neon.vld1q_f32(b + i)));
            for (; i < n; i++) destination[i] += a[i] * b[i];
        }

        static void ScaleAddNeon(float* destination, float scale, float* x, float xScale, int n)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            v128 s = Arm.Neon.vdupq_n_f32(scale);
            v128 xs = Arm.Neon.vdupq_n_f32(xScale);
            int i = 0;
            for (; i + 4 <= n; i += 4)
                Arm.Neon.vst1q_f32(destination + i, Arm.Neon.vfmaq_f32(Arm.Neon.vmulq_f32(s, Arm.Neon.vld1q_f32(destination + i)), xs, Arm.Neon.vld1q_f32(x + i)));
            for (; i < n; i++) destination[i] = scale * destination[i] + xScale * x[i];
        }

        static void AddScaledNeon(float* destination, float* x, float scale, int n)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            v128 s = Arm.Neon.vdupq_n_f32(scale);
            int i = 0;
            for (; i + 4 <= n; i += 4)
                Arm.Neon.vst1q_f32(destination + i, Arm.Neon.vfmaq_f32(Arm.Neon.vld1q_f32(destination + i), s, Arm.Neon.vld1q_f32(x + i)));
            for (; i < n; i++) destination[i] += scale * x[i];
        }

        static float QuantizeInt8Neon(float* x, int n, sbyte* destination)
        {
            if (!Arm.Neon.IsNeonSupported) return 0f;
            float peak = AbsMaxNeon(x, n);
            float scale = peak > 0f ? peak / 127f : 1f;
            float scalarInv = 1f / scale;
            v128 inv = Arm.Neon.vdupq_n_f32(scalarInv);
            sbyte* spill = stackalloc sbyte[8];
            int i = 0;
            for (; i + 4 <= n; i += 4)
            {
                v128 wide = Arm.Neon.vcvtq_s32_f32(Arm.Neon.vmulq_f32(Arm.Neon.vld1q_f32(x + i), inv));
                v64 narrow = Arm.Neon.vqmovn_s32(wide);
                v64 bytes = Arm.Neon.vqmovn_s16(Arm.Neon.vcombine_s16(narrow, narrow));
                Arm.Neon.vst1_s8(spill, bytes);
                *(int*)(destination + i) = *(int*)spill;
            }
            for (; i < n; i++) destination[i] = (sbyte)MathF.Min(MathF.Max(RoundEven(x[i] * scalarInv), -128f), 127f);
            return scale;
        }

        static float FakeA8Neon(float* x, int n)
        {
            float peak = AbsMaxNeon(x, n);
            float scale = peak > 0f ? peak / 127f : 1f;
            RoundTripNeon(x, n, 1f / scale, scale);
            return scale;
        }

        static void SinkhornNeon(float* logits, float* result)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            float* centered = stackalloc float[4];
            float* sums = stackalloc float[4];
            for (int r = 0; r < 4; r++)
            {
                v128 row = Arm.Neon.vld1q_f32(logits + r * 4);
                v128 shift = Arm.Neon.vdupq_n_f32(Arm.Neon.vmaxvq_f32(row));
                Arm.Neon.vst1q_f32(centered, Arm.Neon.vsubq_f32(row, shift));
                for (int c = 0; c < 4; c++) result[r * 4 + c] = MathF.Exp(centered[c]);
            }
            for (int iteration = 0; iteration < 20; iteration++)
            {
                NormRowNeon(result);
                NormRowNeon(result + 4);
                NormRowNeon(result + 8);
                NormRowNeon(result + 12);
                v128 a0 = Arm.Neon.vld1q_f32(result);
                v128 a1 = Arm.Neon.vld1q_f32(result + 4);
                v128 a2 = Arm.Neon.vld1q_f32(result + 8);
                v128 a3 = Arm.Neon.vld1q_f32(result + 12);
                Arm.Neon.vst1q_f32(sums, Arm.Neon.vaddq_f32(Arm.Neon.vaddq_f32(Arm.Neon.vaddq_f32(a0, a1), a2), a3));
                if (sums[0] > 0f && sums[1] > 0f && sums[2] > 0f && sums[3] > 0f)
                {
                    v128 total = Arm.Neon.vld1q_f32(sums);
                    Arm.Neon.vst1q_f32(result, Arm.Neon.vdivq_f32(a0, total));
                    Arm.Neon.vst1q_f32(result + 4, Arm.Neon.vdivq_f32(a1, total));
                    Arm.Neon.vst1q_f32(result + 8, Arm.Neon.vdivq_f32(a2, total));
                    Arm.Neon.vst1q_f32(result + 12, Arm.Neon.vdivq_f32(a3, total));
                }
                else
                {
                    for (int c = 0; c < 4; c++)
                    {
                        float sum = result[c] + result[4 + c] + result[8 + c] + result[12 + c];
                        if (sum > 0f) for (int rr = 0; rr < 4; rr++) result[rr * 4 + c] /= sum;
                    }
                }
            }
        }

        static void NormRowNeon(float* row)
        {
            if (!Arm.Neon.IsNeonSupported) return;
            v128 v = Arm.Neon.vld1q_f32(row);
            float* lanes = stackalloc float[4];
            Arm.Neon.vst1q_f32(lanes, v);
            Arm.Neon.vst1q_f32(row, Arm.Neon.vdivq_f32(v, Arm.Neon.vdupq_n_f32(lanes[0] + lanes[1] + lanes[2] + lanes[3])));
        }

        const float RoundBias = 12582912f;

        static float RoundEven(float x)
        {
            return (x + RoundBias) - RoundBias;
        }

        static float AbsMaxScalar(float* x, int n)
        {
            float peak = 0f;
            for (int i = 0; i < n; i++) peak = MathF.Max(peak, MathF.Abs(x[i]));
            return peak;
        }

        static void RoundTripScalar(float* x, int n, float inverse, float scale)
        {
            for (int i = 0; i < n; i++) x[i] = MathF.Min(MathF.Max(RoundEven(x[i] * inverse), -128f), 127f) * scale;
        }

        static float SumOfSquaresScalar(float* x, int n)
        {
            float sum = 0f;
            for (int i = 0; i < n; i++) sum += x[i] * x[i];
            return sum;
        }

        static float InverseRmsScalar(float* x, int n)
        {
            return 1f / MathF.Sqrt(SumOfSquaresScalar(x, n) / n + RmsEpsilon);
        }

        static float SigmoidScalar(float x)
        {
            return 1f / (1f + MathF.Exp(-x));
        }

        static float DotScalar(float* a, float* b, int n)
        {
            float sum = 0f;
            for (int i = 0; i < n; i++) sum += a[i] * b[i];
            return sum;
        }

        static void RmsUnitScalar(float* x, int n, float* destination)
        {
            float inverse = InverseRmsScalar(x, n);
            for (int i = 0; i < n; i++) destination[i] = x[i] * inverse;
        }

        static void ZeroCenteredRmsScalar(float* x, float* scale, int n, float* destination)
        {
            float inverse = InverseRmsScalar(x, n);
            for (int i = 0; i < n; i++) destination[i] = (1f + scale[i]) * x[i] * inverse;
        }

        static void RmsFakeA8Scalar(float* x, int n, float* destination)
        {
            float inverse = InverseRmsScalar(x, n);
            float peak = 0f;
            for (int i = 0; i < n; i++)
            {
                destination[i] = x[i] * inverse;
                peak = MathF.Max(peak, MathF.Abs(destination[i]));
            }
            float scale = peak > 0f ? peak / 127f : 1f;
            float round = 1f / scale;
            for (int i = 0; i < n; i++) destination[i] = MathF.Min(MathF.Max(RoundEven(destination[i] * round), -128f), 127f) * scale;
        }

        static void CenteredRmsFakeA8Scalar(float* x, float* scale, int n, float* destination)
        {
            float inverse = InverseRmsScalar(x, n);
            float peak = 0f;
            for (int i = 0; i < n; i++)
            {
                destination[i] = (1f + scale[i]) * x[i] * inverse;
                peak = MathF.Max(peak, MathF.Abs(destination[i]));
            }
            float factor = peak > 0f ? peak / 127f : 1f;
            float round = 1f / factor;
            for (int i = 0; i < n; i++) destination[i] = MathF.Min(MathF.Max(RoundEven(destination[i] * round), -128f), 127f) * factor;
        }

        static void GateFakeA8Scalar(float* x, float* gate, int n)
        {
            float peak = 0f;
            for (int i = 0; i < n; i++)
            {
                x[i] *= SigmoidScalar(gate[i]);
                peak = MathF.Max(peak, MathF.Abs(x[i]));
            }
            float scale = peak > 0f ? peak / 127f : 1f;
            float round = 1f / scale;
            for (int i = 0; i < n; i++) x[i] = MathF.Min(MathF.Max(RoundEven(x[i] * round), -128f), 127f) * scale;
        }

        static void PostNormAddScalar(float* residual, float* x, float* scale, float gate, int n)
        {
            float inverse = InverseRmsScalar(x, n);
            for (int i = 0; i < n; i++) residual[i] += gate * ((1f + scale[i]) * x[i] * inverse);
        }

        static void RopeScalar(float* x, int heads, int headDim, float* cos, float* sin)
        {
            int half = headDim / 2;
            for (int h = 0; h < heads; h++)
            {
                float* lo = x + h * headDim;
                float* hi = lo + half;
                for (int i = 0; i < half; i++)
                {
                    float a = lo[i];
                    float b = hi[i];
                    lo[i] = a * cos[i] - b * sin[i];
                    hi[i] = b * cos[i] + a * sin[i];
                }
            }
        }

        static void Mix4Scalar(float* s, int dim, float w0, float w1, float w2, float w3, float* destination)
        {
            for (int c = 0; c < dim; c++) destination[c] = w0 * s[c] + w1 * s[dim + c] + w2 * s[2 * dim + c] + w3 * s[3 * dim + c];
        }

        static void Combine4Scalar(float* s, int dim, float w0, float w1, float w2, float w3, float* y, float post, float* destination)
        {
            for (int c = 0; c < dim; c++) destination[c] = post * y[c] + w0 * s[c] + w1 * s[dim + c] + w2 * s[2 * dim + c] + w3 * s[3 * dim + c];
        }

        static void CombineDiff4Scalar(float* s, int dim, float w0, float w1, float w2, float w3, float* x, float* u, float post, float* destination)
        {
            for (int c = 0; c < dim; c++) destination[c] = post * (x[c] - u[c]) + w0 * s[c] + w1 * s[dim + c] + w2 * s[2 * dim + c] + w3 * s[3 * dim + c];
        }

        static void Taps3Scalar(float* taps, int width, float* current, float* destination)
        {
            for (int c = 0; c < width; c++) destination[c] = taps[c] * current[c] + taps[width + c] * current[c - width] + taps[2 * width + c] * current[c - 2 * width];
        }

        static void MultiplyAccumulateScalar(float* destination, float* a, float* b, int n)
        {
            for (int i = 0; i < n; i++) destination[i] += a[i] * b[i];
        }

        static void ScaleAddScalar(float* destination, float scale, float* x, float xScale, int n)
        {
            for (int i = 0; i < n; i++) destination[i] = scale * destination[i] + xScale * x[i];
        }

        static void AddScaledScalar(float* destination, float* x, float scale, int n)
        {
            for (int i = 0; i < n; i++) destination[i] += scale * x[i];
        }

        static float QuantizeInt8Scalar(float* x, int n, sbyte* destination)
        {
            float peak = AbsMaxScalar(x, n);
            float scale = peak > 0f ? peak / 127f : 1f;
            float inverse = 1f / scale;
            for (int i = 0; i < n; i++) destination[i] = (sbyte)MathF.Min(MathF.Max(RoundEven(x[i] * inverse), -128f), 127f);
            return scale;
        }

        static float FakeA8Scalar(float* x, int n)
        {
            float peak = AbsMaxScalar(x, n);
            float scale = peak > 0f ? peak / 127f : 1f;
            RoundTripScalar(x, n, 1f / scale, scale);
            return scale;
        }

        static void SinkhornScalar(float* logits, float* result)
        {
            for (int r = 0; r < 4; r++)
            {
                float peak = MathF.Max(MathF.Max(logits[r * 4], logits[r * 4 + 1]), MathF.Max(logits[r * 4 + 2], logits[r * 4 + 3]));
                for (int c = 0; c < 4; c++) result[r * 4 + c] = MathF.Exp(logits[r * 4 + c] - peak);
            }
            for (int iteration = 0; iteration < 20; iteration++)
            {
                for (int r = 0; r < 4; r++)
                {
                    float sum = result[r * 4] + result[r * 4 + 1] + result[r * 4 + 2] + result[r * 4 + 3];
                    for (int c = 0; c < 4; c++) result[r * 4 + c] /= sum;
                }
                for (int c = 0; c < 4; c++)
                {
                    float sum = result[c] + result[4 + c] + result[8 + c] + result[12 + c];
                    if (sum > 0f) for (int r = 0; r < 4; r++) result[r * 4 + c] /= sum;
                }
            }
        }

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void RmsFakeA8Fn(float* x, int n, float* destination);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void CenteredRmsFakeA8Fn(float* x, float* scale, int n, float* destination);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void GateFakeA8Fn(float* x, float* gate, int n);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void PostNormAddFn(float* residual, float* x, float* scale, float gate, int n);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void CombineDiff4Fn(float* s, int dim, float w0, float w1, float w2, float w3, float* x, float* u, float post, float* destination);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void Mix4Fn(float* s, int dim, float w0, float w1, float w2, float w3, float* destination);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void Combine4Fn(float* s, int dim, float w0, float w1, float w2, float w3, float* y, float post, float* destination);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void Taps3Fn(float* taps, int width, float* current, float* destination);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void RopeFn(float* x, int heads, int headDim, float* cos, float* sin);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void ZeroCenteredRmsFn(float* x, float* scale, int n, float* destination);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void RmsUnitFn(float* x, int n, float* destination);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate float DotFn(float* a, float* b, int n);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void AddScaledFn(float* destination, float* x, float scale, int n);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void ScaleAddFn(float* destination, float scale, float* x, float xScale, int n);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void MultiplyAccumulateFn(float* destination, float* a, float* b, int n);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate float QuantizeInt8Fn(float* x, int n, sbyte* destination);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate float FakeA8Fn(float* x, int n);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        public delegate void Sinkhorn4x4Fn(float* logits, float* result);

        public static bool IsInstalled =>
            Kernels.Active.RmsFakeA8 != 0 && Kernels.Active.CenteredRmsFakeA8 != 0 &&
            Kernels.Active.GateFakeA8 != 0 && Kernels.Active.PostNormAdd != 0 &&
            Kernels.Active.CombineDiff4 != 0 && Kernels.Active.Mix4 != 0 &&
            Kernels.Active.Combine4 != 0 && Kernels.Active.Taps3 != 0 &&
            Kernels.Active.Rope != 0 && Kernels.Active.ZeroCenteredRms != 0 &&
            Kernels.Active.RmsUnit != 0 && Kernels.Active.Dot != 0 &&
            Kernels.Active.AddScaled != 0 && Kernels.Active.ScaleAdd != 0 &&
            Kernels.Active.MultiplyAccumulate != 0 && Kernels.Active.QuantizeInt8 != 0 &&
            Kernels.Active.FakeA8 != 0 && Kernels.Active.Sinkhorn4x4 != 0;

        public static void Install()
        {
            if (Kernels.TryInstallSidecar() || IsInstalled)
                return;
            KernelTable table = Kernels.Active;
            bool changed = false;
            if (table.RmsFakeA8 == 0) { table.RmsFakeA8 = Compile<RmsFakeA8Fn>(InvokeRmsFakeA8, "RmsFakeA8"); changed = true; }
            if (table.CenteredRmsFakeA8 == 0) { table.CenteredRmsFakeA8 = Compile<CenteredRmsFakeA8Fn>(InvokeCenteredRmsFakeA8, "CenteredRmsFakeA8"); changed = true; }
            if (table.GateFakeA8 == 0) { table.GateFakeA8 = Compile<GateFakeA8Fn>(InvokeGateFakeA8, "GateFakeA8"); changed = true; }
            if (table.PostNormAdd == 0) { table.PostNormAdd = Compile<PostNormAddFn>(InvokePostNormAdd, "PostNormAdd"); changed = true; }
            if (table.CombineDiff4 == 0) { table.CombineDiff4 = Compile<CombineDiff4Fn>(InvokeCombineDiff4, "CombineDiff4"); changed = true; }
            if (table.Mix4 == 0) { table.Mix4 = Compile<Mix4Fn>(InvokeMix4, "Mix4"); changed = true; }
            if (table.Combine4 == 0) { table.Combine4 = Compile<Combine4Fn>(InvokeCombine4, "Combine4"); changed = true; }
            if (table.Taps3 == 0) { table.Taps3 = Compile<Taps3Fn>(InvokeTaps3, "Taps3"); changed = true; }
            if (table.Rope == 0) { table.Rope = Compile<RopeFn>(InvokeRope, "Rope"); changed = true; }
            if (table.ZeroCenteredRms == 0) { table.ZeroCenteredRms = Compile<ZeroCenteredRmsFn>(InvokeZeroCenteredRms, "ZeroCenteredRms"); changed = true; }
            if (table.RmsUnit == 0) { table.RmsUnit = Compile<RmsUnitFn>(InvokeRmsUnit, "RmsUnit"); changed = true; }
            if (table.Dot == 0) { table.Dot = Compile<DotFn>(InvokeDot, "Dot"); changed = true; }
            if (table.AddScaled == 0) { table.AddScaled = Compile<AddScaledFn>(InvokeAddScaled, "AddScaled"); changed = true; }
            if (table.ScaleAdd == 0) { table.ScaleAdd = Compile<ScaleAddFn>(InvokeScaleAdd, "ScaleAdd"); changed = true; }
            if (table.MultiplyAccumulate == 0) { table.MultiplyAccumulate = Compile<MultiplyAccumulateFn>(InvokeMultiplyAccumulate, "MultiplyAccumulate"); changed = true; }
            if (table.QuantizeInt8 == 0) { table.QuantizeInt8 = Compile<QuantizeInt8Fn>(InvokeQuantizeInt8, "QuantizeInt8"); changed = true; }
            if (table.FakeA8 == 0) { table.FakeA8 = Compile<FakeA8Fn>(InvokeFakeA8, "FakeA8"); changed = true; }
            if (table.Sinkhorn4x4 == 0) { table.Sinkhorn4x4 = Compile<Sinkhorn4x4Fn>(InvokeSinkhorn4x4, "Sinkhorn4x4"); changed = true; }
            if (changed)
                BurstKernelLifecycle.Publish(table, Kernels.IsInstalled ? Kernels.Provider + "+rowops" : "burst-rowops");
        }

        static nint Compile<T>(T entry, string name) where T : Delegate
        {
            FunctionPointer<T> compiled = BurstCompiler.CompileFunctionPointer<T>(entry);
            if (!compiled.IsCreated)
                throw new InvalidOperationException(
                    "N38: Burst refused to compile BurstRowOps." + name + ". " +
                    "The kernel must live in package source (H6); " +
                    "a precompiled DLL entry cannot be compiled.");
            return (nint)compiled.Value;
        }
    }
}
