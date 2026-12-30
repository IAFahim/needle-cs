using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal static class PeelDirectTensorLayouts
{
    internal static void Verify(ReadOnlySpan<byte> bytes,string expected,string name)
    {
        if(!Convert.ToHexString(SHA256.HashData(bytes)).Equals(expected,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected exact initializer/derived identity: "+name);
    }

    internal static PeelTensor Require(PeelPinnedModelTensors table,string name,PeelTensorType type,string sha,params int[] shape)
    {
        var t=table.Require(name,type,shape);Verify(t.Bytes,sha,name);return t;
    }

    internal static float[] Floats(PeelPinnedModelTensors table,string name,string sha,params int[] shape)
    {
        var a=Require(table,name,PeelTensorType.Float,sha,shape).CopyFloats();
        foreach(float v in a)if(!float.IsFinite(v))throw new InvalidDataException("Nonfinite initializer "+name);
        return a;
    }

    internal static sbyte[] Matrix(PeelPinnedModelTensors table,string name,string zeroName,int input,int output,string rawSha,string transposedSha)
    {
        table.RequireZero(zeroName,output);
        var a=Require(table,name,PeelTensorType.Int8,rawSha,input,output).CopyTransposedInt8();
        Verify(MemoryMarshal.AsBytes(a.AsSpan()),transposedSha,name+" transpose");
        return a;
    }

    internal static float[] Depthwise(PeelPinnedModelTensors table,string name,int channels,int kernel,string rawSha,string transposedSha)
    {
        float[] a=Floats(table,name,rawSha,channels,1,kernel),b=new float[checked(channels*kernel)];
        for(int c=0;c<channels;c++)for(int k=0;k<kernel;k++)b[k*channels+c]=a[c*kernel+k];
        Verify(MemoryMarshal.AsBytes(b.AsSpan()),transposedSha,name+" [K,C]");
        return b;
    }
}
