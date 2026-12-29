using System;
using System.Buffers.Binary;
using System.IO;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal static class PeelInitialTensorData
{
    internal static void VerifyDigest(ReadOnlySpan<byte> bytes,string sha,string name)
    {
        if(!Convert.ToHexString(SHA256.HashData(bytes)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected initializer identity: "+name);
    }

    internal static PeelTensor Require(PeelPinnedModelTensors table,string name,PeelTensorType type,string sha,params int[] shape)
    {
        var t=table.Require(name,type,shape);
        VerifyDigest(t.Bytes,sha,name);
        return t;
    }

    internal static float[] Floats(PeelPinnedModelTensors table,string name,string sha,params int[] shape)
    {
        var values=Require(table,name,PeelTensorType.Float,sha,shape).CopyFloats();
        foreach(float v in values)
            if(!float.IsFinite(v))throw new InvalidDataException("Nonfinite initializer: "+name);
        return values;
    }

    private static void Float(PeelPinnedModelTensors t,string name,string sha,float expected)
    {
        var value=Require(t,name,PeelTensorType.Float,sha);
        if(BinaryPrimitives.ReadInt32LittleEndian(value.Bytes)!=BitConverter.SingleToInt32Bits(expected))
            throw new InvalidDataException("Unexpected pinned scalar: "+name);
    }

    private static void Long(PeelPinnedModelTensors t,string name,string sha,long expected,params int[] shape)
    {
        var value=Require(t,name,PeelTensorType.Int64,sha,shape);
        if(BinaryPrimitives.ReadInt64LittleEndian(value.Bytes)!=expected)
            throw new InvalidDataException("Unexpected pinned shape constant: "+name);
    }

    internal static void VerifyGraphConstants(PeelPinnedModelTensors t)
    {
        Long(t,"/b/3/encoder/2/self_attn_weights/Constant_13_output_0","7c9fa136d4413fa6173637e883b6998d32e1d675f88cddff9dcbcf331820f4b8",1,1);
        Float(t,"/b/2/encoder/0/feed_forward3/out_proj/Constant_1_output_0","e00e5eb9444182f352323374ef4e08ebcb784725fdd4fd612d7730540b3e0c8c",1f);
        Float(t,"/b/3/encoder/2/conv_module2/Constant_6_output_0","df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",0f);
        Float(t,"/b/1/encoder/1/conv_module2/out_proj/Constant_3_output_0","ba928cb768da7604c05d4529325bee0501d04e04d7fc900464d889a65d99433a",0.08f);
        Float(t,"/b/1/encoder/1/conv_module1/out_proj/Constant_4_output_0","5df4ef07efd65f4ef474f89aee807ba1d63f0e39fa35a019f395b4e3778db374",0.3132616877555847f);
        Float(t,"/b/0/layers.0/feed_forward1/out_proj/Constant_output_0","4f4b9b7d8b86633e2824e2f439819357b0cd010ab410ea1a691b12c5f94e91e0",4f);
        Float(t,"/b/2/encoder/2/feed_forward2/out_proj/Constant_4_output_0","183e462f90840876bf8300fbf7dc8b7e0d0a730a465c3f1a412f5cb37b484ba6",0.035f);
        Long(t,"/b/1/encoder/0/self_attn1/Constant_4_output_0","35be322d094f9d154a8aba4733b8497f180353bd7ae7b0a15f90b586b549f28b",3);
        Long(t,"/b/2/encoder/2/self_attn_weights/Constant_26_output_0","7c9fa136d4413fa6173637e883b6998d32e1d675f88cddff9dcbcf331820f4b8",1);
        Long(t,"onnx::Unsqueeze_5152","af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc",0,1);
        Long(t,"onnx::Gather_4673","d86e8112f3c4c4442126f8e9f44f16867da487f29052bf91b810457db34209a4",2);
        Long(t,"/b/3/encoder/3/self_attn_weights/Constant_25_output_0","af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc",0);
        Float(t,"/b/3/encoder/2/norm/Constant_output_0","d88c86f15bbea365d658ad95a81d45367c465f7af6f7264fb077f01747ddc77d",2f);
        Float(t,"/b/0/layers.0/norm/Constant_1_output_0","c34fde18c1b8ec18aa9dd952cdbbcce00cf0505358e6cfcce5a6fe795e1d019b",-0.5f);
        Float(t,"/a/out_norm/Exp_output_0","df24b7a398518524d5c71882b4141f76880d89c16f09f7e2311a012ff0b42a93",0.42858564853668213f);
    }
}

internal sealed class PeelInitialEncoderModel
{
    internal readonly PeelEncoderStem Stem;
    internal readonly PeelConvNext ConvNext;
    internal readonly PeelEncoderProjection Projection;

    private PeelInitialEncoderModel(PeelEncoderStem stem,PeelConvNext convNext,PeelEncoderProjection projection)
    {
        Stem=stem;ConvNext=convNext;Projection=projection;
    }

    internal static PeelInitialEncoderModel LoadPinned(string directory)
    {
        var table=PeelPinnedModelTensors.Open(PeelPinnedGraph.Encoder,directory);
        PeelInitialTensorData.VerifyGraphConstants(table);
        return new PeelInitialEncoderModel(PeelEncoderStem.LoadPinned(table),PeelConvNext.LoadPinned(table),PeelEncoderProjection.LoadPinned(table));
    }
}
