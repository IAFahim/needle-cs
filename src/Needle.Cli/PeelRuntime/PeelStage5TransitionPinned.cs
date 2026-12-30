namespace Needle.Experimental.Peel;

internal sealed partial class PeelEncoderTransition
{
    internal static PeelEncoderTransition LoadStage5Pinned(PeelPinnedModelTensors t) =>
        new(5,256,384,2,
            PeelDirectTensorLayouts.Floats(t,"onnx::Mul_10329","3c4953633fc825823d7763f02740d69b277b76f006bd597fc25fa8f348a0d026",2,1,1),
            PeelDirectTensorLayouts.Floats(t,"b.encoders.5.out_combiner.bypass_scale","764075aad8ac24b0846ac8b4f4f394a78f9ea1d58b4bc37febc1d6d7b161e431",256));
}

internal sealed partial class PeelStage4ToStage5
{
    internal static PeelStage4ToStage5 LoadPinned(PeelPinnedModelTensors t) =>
        LoadPinned(t,out _,out _);

    internal static PeelStage4ToStage5 LoadPinned(PeelPinnedModelTensors t,out PeelEncoderTransition stage4,out PeelEncoderTransition stage5)
    {
        stage4=PeelEncoderTransition.LoadStage4Pinned(t);
        stage5=PeelEncoderTransition.LoadStage5Pinned(t);
        return new(stage4,stage5,PeelTransitionReduction.OrtCpu1232);
    }
}
