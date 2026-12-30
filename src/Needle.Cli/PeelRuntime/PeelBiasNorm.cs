using System;

namespace Needle.Peel.Native;

internal static class PeelBiasNorm
{
    public static void Normalize(ReadOnlySpan<float> input, ReadOnlySpan<float> bias,
                                 float scale, Span<float> destination,bool ortCpu1232X64=false)
    {
        int c = Validate(input, bias, destination);
        if(ortCpu1232X64 && (c<8||(c&7)!=0))throw new ArgumentException("Pinned packet reduction requires complete 8-lane row.");
        RejectShiftedOverlap(input, destination);
        RejectAnyOverlap(bias, destination);
        for (int start = 0; start < input.Length; start += c)
        {
            float factor = Factor(input.Slice(start, c), bias, scale,ortCpu1232X64);
            for (int j = 0; j < c; j++)
                destination[start + j] = input[start + j] * factor;
        }
    }

    public static void Bypass(ReadOnlySpan<float> processed, ReadOnlySpan<float> original,
                              ReadOnlySpan<float> bypassScale, Span<float> destination)
    {
        int c = Validate(processed, bypassScale, destination);
        if (original.Length != processed.Length)
            throw new ArgumentException("Residual input lengths must match.", nameof(original));
        RejectShiftedOverlap(processed, destination);
        RejectShiftedOverlap(original, destination);
        RejectAnyOverlap(bypassScale, destination);
        for (int start = 0; start < processed.Length; start += c)
            for (int j = 0; j < c; j++)
            {
                int i = start + j;
                float residual = original[i];
                float correction = (processed[i] - residual) * bypassScale[j];
                destination[i] = residual + correction;
            }
    }

    public static void NormalizeAndBypass(ReadOnlySpan<float> input, ReadOnlySpan<float> original,
                                          ReadOnlySpan<float> bias, float scale,
                                          ReadOnlySpan<float> bypassScale, Span<float> destination,bool ortCpu1232X64=false)
    {
        int c = Validate(input, bias, destination);
        if(ortCpu1232X64 && (c<8||(c&7)!=0))throw new ArgumentException("Pinned packet reduction requires complete 8-lane row.");
        if (original.Length != input.Length)
            throw new ArgumentException("Residual input lengths must match.", nameof(original));
        if (bypassScale.Length != c)
            throw new ArgumentException("Bypass scale width must match.", nameof(bypassScale));
        RejectShiftedOverlap(input, destination);
        RejectShiftedOverlap(original, destination);
        RejectAnyOverlap(bias, destination);
        RejectAnyOverlap(bypassScale, destination);
        for (int start = 0; start < input.Length; start += c)
        {
            float factor = Factor(input.Slice(start, c), bias, scale,ortCpu1232X64);
            for (int j = 0; j < c; j++)
            {
                int i = start + j;
                float normalized = input[i] * factor;
                float residual = original[i];
                float correction = (normalized - residual) * bypassScale[j];
                destination[i] = residual + correction;
            }
        }
    }

    private static float Factor(ReadOnlySpan<float> row, ReadOnlySpan<float> bias, float scale,bool ortCpu1232X64)
    {
        float sum = 0f;
        if(!ortCpu1232X64)for (int j = 0; j < row.Length; j++)
        {
            float centered = row[j] - bias[j];
            float squared = centered * centered;
            sum += squared;
        }
        float mean = ortCpu1232X64?ReferenceMean(row,bias):sum / row.Length;
        return MathF.Pow(mean, -0.5f) * scale;
    }

    internal static float ReferenceMean(ReadOnlySpan<float> row,ReadOnlySpan<float> bias)
    {
        if(row.Length!=bias.Length||row.Length<8||(row.Length&7)!=0)throw new ArgumentException("Pinned packet shape.");
        Span<float> lanes=stackalloc float[8];
        for(int j=0;j<8;j++){float d=row[j]-bias[j];lanes[j]=d*d;}
        for(int j=8;j<row.Length;j+=8)for(int k=0;k<8;k++)
        {float d=row[j+k]-bias[j+k];float square=d*d;lanes[k]+=square;}
        float a=lanes[0]+lanes[4],b=lanes[1]+lanes[5],c=lanes[2]+lanes[6],d1=lanes[3]+lanes[7];
        return ((a+c)+(b+d1))/row.Length;
    }

    private static int Validate(ReadOnlySpan<float> input, ReadOnlySpan<float> parameter,
                                Span<float> destination)
    {
        int c = parameter.Length;
        if (c == 0 || input.Length % c != 0)
            throw new ArgumentException("Input must contain complete nonempty feature rows.");
        if (destination.Length != input.Length)
            throw new ArgumentException("Destination length must match.", nameof(destination));
        return c;
    }

    private static void RejectShiftedOverlap(ReadOnlySpan<float> source, Span<float> destination)
    {
        if (source.Overlaps(destination, out int offset) && offset != 0)
            throw new ArgumentException("Partial input/destination overlap.");
    }

    private static void RejectAnyOverlap(ReadOnlySpan<float> parameter, Span<float> destination)
    {
        if (parameter.Overlaps(destination))
            throw new ArgumentException("Parameters must not overlap destination.");
    }
}
