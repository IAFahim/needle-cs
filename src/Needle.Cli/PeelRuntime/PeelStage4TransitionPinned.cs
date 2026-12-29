namespace Needle.Experimental.Peel;

internal static class PeelStage4TransitionPinnedData
{
    internal static float[] Weights(PeelPinnedModelTensors table)=>
        PeelDirectTensorLayouts.Floats(table,"onnx::Mul_10162","7091561d6854ea85fd19463a8feed0547a88e5c2dd32606799f120d121bc6502",4,1,1);
    internal static float[] Bypass(PeelPinnedModelTensors table)=>
        PeelDirectTensorLayouts.Floats(table,"b.encoders.4.out_combiner.bypass_scale","f000767ed959c65af9103601f3a4cf5524dc9f2d24ff57312222a74993519f07",384);
}

internal sealed partial class PeelEncoderTransition
{
    internal static PeelEncoderTransition LoadStage4Pinned(PeelPinnedModelTensors table)=>
        new(4,384,512,4,PeelStage4TransitionPinnedData.Weights(table),PeelStage4TransitionPinnedData.Bypass(table));
}
