using System;

namespace Unity.Burst.Intrinsics;

public readonly struct v128
{
    readonly int lane0, lane1, lane2, lane3;

    v128(int lane0, int lane1, int lane2, int lane3) =>
        (this.lane0, this.lane1, this.lane2, this.lane3) = (lane0, lane1, lane2, lane3);

    public int Int(int lane) => lane switch { 0 => lane0, 1 => lane1, 2 => lane2, _ => lane3 };

    public float Float(int lane) => BitConverter.Int32BitsToSingle(Int(lane));

    public static v128 OfInts(Func<int, int> lane) => new(lane(0), lane(1), lane(2), lane(3));

    public static v128 OfFloats(Func<int, float> lane) => OfInts(i => BitConverter.SingleToInt32Bits(lane(i)));
}

public static class Arm
{
    public static unsafe class Neon
    {
        public static bool IsNeonSupported => true;

        public static v128 vdupq_n_f32(float value) => v128.OfFloats(_ => value);
        public static v128 vdupq_n_s32(int value) => v128.OfInts(_ => value);
        public static v128 vdupq_n_u32(uint value) => v128.OfInts(_ => (int)value);

        public static v128 vld1q_f32(float* source) => v128.OfFloats(i => source[i]);
        public static void vst1q_f32(float* destination, v128 a) => vst1q_s32((int*)destination, a);
        public static void vst1q_u32(uint* destination, v128 a) => vst1q_s32((int*)destination, a);
        public static void vst1q_s32(int* destination, v128 a)
        {
            for (var i = 0; i < 4; i++) destination[i] = a.Int(i);
        }

        public static v128 vaddq_f32(v128 a, v128 b) => v128.OfFloats(i => a.Float(i) + b.Float(i));
        public static v128 vsubq_f32(v128 a, v128 b) => v128.OfFloats(i => a.Float(i) - b.Float(i));
        public static v128 vmulq_f32(v128 a, v128 b) => v128.OfFloats(i => a.Float(i) * b.Float(i));
        public static v128 vdivq_f32(v128 a, v128 b) => v128.OfFloats(i => a.Float(i) / b.Float(i));
        public static v128 vfmaq_f32(v128 a, v128 b, v128 c) => v128.OfFloats(i => MathF.FusedMultiplyAdd(b.Float(i), c.Float(i), a.Float(i)));
        public static v128 vminq_f32(v128 a, v128 b) => v128.OfFloats(i => MathF.Min(a.Float(i), b.Float(i)));
        public static v128 vmaxq_f32(v128 a, v128 b) => v128.OfFloats(i => MathF.Max(a.Float(i), b.Float(i)));
        public static v128 vabsq_f32(v128 a) => v128.OfFloats(i => MathF.Abs(a.Float(i)));
        public static v128 vnegq_f32(v128 a) => v128.OfFloats(i => -a.Float(i));
        public static v128 vrndnq_f32(v128 a) => v128.OfFloats(i => MathF.Round(a.Float(i), MidpointRounding.ToEven));
        public static v128 vpaddq_f32(v128 a, v128 b) => v128.OfFloats(i => i < 2 ? a.Float(2 * i) + a.Float(2 * i + 1) : b.Float(2 * i - 4) + b.Float(2 * i - 3));
        public static float vmaxvq_f32(v128 a) => MathF.Max(MathF.Max(a.Float(0), a.Float(1)), MathF.Max(a.Float(2), a.Float(3)));
        public static float vgetq_lane_f32(v128 a, int lane) => a.Float(lane);

        public static v128 vaddq_s32(v128 a, v128 b) => v128.OfInts(i => unchecked(a.Int(i) + b.Int(i)));
        public static v128 vaddq_u32(v128 a, v128 b) => vaddq_s32(a, b);
        public static v128 vshlq_n_s32(v128 a, int bits) => v128.OfInts(i => a.Int(i) << bits);
        public static v128 vshlq_n_u32(v128 a, int bits) => vshlq_n_s32(a, bits);
        public static v128 vcvtnq_s32_f32(v128 a) => v128.OfInts(i => (int)Math.Clamp(RoundToEven(a.Float(i)), int.MinValue, int.MaxValue));
        public static v128 vcvtnq_u32_f32(v128 a) => v128.OfInts(i => (int)(uint)Math.Clamp(RoundToEven(a.Float(i)), uint.MinValue, uint.MaxValue));

        static double RoundToEven(float value) => float.IsNaN(value) ? 0 : Math.Round((double)value, MidpointRounding.ToEven);
    }
}
