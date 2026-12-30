using System;
using L = Needle.Experimental.Peel.PeelDirectTensorLayouts;

namespace Needle.Experimental.Peel;

internal static class PeelStage4Layer2PinnedData
{
    internal static sbyte[] Matrix(PeelPinnedModelTensors t,string name,string zero,int input,int output,string rawSha,string normalizedSha,string zeroSha)
    {
        L.Require(t,zero,PeelTensorType.Int8,zeroSha,output);
        return L.Matrix(t,name,zero,input,output,rawSha,normalizedSha);
    }

    internal static void VerifyConstants(PeelPinnedModelTensors t)
    {
        L.Require(t,"/b/0/layers.0/feed_forward1/out_proj/Constant_output_0",PeelTensorType.Float,"4f4b9b7d8b86633e2824e2f439819357b0cd010ab410ea1a691b12c5f94e91e0");
        L.Require(t,"/b/2/encoder/0/feed_forward3/out_proj/Constant_1_output_0",PeelTensorType.Float,"e00e5eb9444182f352323374ef4e08ebcb784725fdd4fd612d7730540b3e0c8c");
        L.Require(t,"/b/2/encoder/2/conv_module2/out_proj/Constant_2_output_0",PeelTensorType.Float,"d7173dd8a9e81deded3f2e4719ef149effbd21afd81da9d10ed50b5dff69a708");
        L.Require(t,"/b/1/encoder/1/conv_module2/out_proj/Constant_3_output_0",PeelTensorType.Float,"ba928cb768da7604c05d4529325bee0501d04e04d7fc900464d889a65d99433a");
        L.Require(t,"/b/2/encoder/2/feed_forward2/out_proj/Constant_4_output_0",PeelTensorType.Float,"183e462f90840876bf8300fbf7dc8b7e0d0a730a465c3f1a412f5cb37b484ba6");
        L.Require(t,"/b/3/encoder/2/nonlin_attention/Constant_2_output_0",PeelTensorType.Int64,"d86e8112f3c4c4442126f8e9f44f16867da487f29052bf91b810457db34209a4",1);
        L.Require(t,"/b/3/encoder/1/nonlin_attention/Constant_5_output_0",PeelTensorType.Int64,"35be322d094f9d154a8aba4733b8497f180353bd7ae7b0a15f90b586b549f28b",1);
        L.Require(t,"onnx::Unsqueeze_5152",PeelTensorType.Int64,"af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc",1);
        L.Require(t,"/b/3/encoder/1/nonlin_attention/Constant_15_output_0",PeelTensorType.Int64,"12a3ae445661ce5dee78d0650d33362dec29c4f82af05e7e57fb595bbbacf0ca",1);
        L.Require(t,"/b/2/encoder/2/self_attn_weights/Constant_26_output_0",PeelTensorType.Int64,"7c9fa136d4413fa6173637e883b6998d32e1d675f88cddff9dcbcf331820f4b8");
        L.Require(t,"/b/3/encoder/3/self_attn_weights/Constant_25_output_0",PeelTensorType.Int64,"af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc");
        L.Require(t,"/b/2/encoder/0/nonlin_attention/Constant_10_output_0",PeelTensorType.Int64,"4196f20b32d12bc3331ca33815b1d24b71914a6217f1b3b284ff761600ea8437",1);
        L.Require(t,"onnx::Gather_4673",PeelTensorType.Int64,"d86e8112f3c4c4442126f8e9f44f16867da487f29052bf91b810457db34209a4");
        L.Require(t,"/b/3/encoder/2/self_attn_weights/Constant_19_output_0",PeelTensorType.Int64,"f0a0278e4372459cca6159cd5e71cfee638302a7b9ca9b05c34181ac0a65ac5d",1);
        L.Require(t,"/b/1/encoder/1/self_attn_weights/Constant_8_output_0",PeelTensorType.Int64,"2e22fd435060cd5d3cf5e3ef39f79e198b35bd2c4af31974db36601b3a2f4c91",1);
        L.Require(t,"/b/Constant_10_output_0",PeelTensorType.Int64,"6a69a6cc7473a16302890cd2a9e93e347281f6ea0e1bb784e589753bed0b3324",1);
        L.Require(t,"/b/3/encoder/2/self_attn_weights/Constant_13_output_0",PeelTensorType.Int64,"7c9fa136d4413fa6173637e883b6998d32e1d675f88cddff9dcbcf331820f4b8",1);
        L.Require(t,"/b/2/upsample/Constant_9_output_0",PeelTensorType.Int64,"12a3ae445661ce5dee78d0650d33362dec29c4f82af05e7e57fb595bbbacf0ca");
        L.Require(t,"/b/1/encoder/0/self_attn1/Constant_4_output_0",PeelTensorType.Int64,"35be322d094f9d154a8aba4733b8497f180353bd7ae7b0a15f90b586b549f28b");
        L.Require(t,"/b/1/encoder/1/self_attn_weights/Constant_15_output_0",PeelTensorType.Int64,"9d4ac218fb54041e3a70a8e14db1ea1af9f570f4842b4702ef9323f1ad8f0ec4",1);
        L.Require(t,"/b/1/encoder/0/self_attn_weights/Constant_4_output_0",PeelTensorType.Int64,"b1b0bee5378188f5250138bcce25855f2617f9c55b20b9628e13d367c47404a9",1);
        L.Require(t,"/b/5/encoder/1/self_attn_weights/Constant_36_output_0",PeelTensorType.Float,"00d709fdec706cdb4f4f76866422f556bed75c0f978f132a18bc5edb0408b0ad");
        L.Require(t,"const_transpose_optimizer_token_50",PeelTensorType.Int64,"e92b80d2ee5ab0f63d286728dc9849450b7cf439c2c2718d3bac632a510fd50c",3);
        L.Require(t,"/b/3/encoder/2/conv_module2/Constant_6_output_0",PeelTensorType.Float,"df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119");
        L.Require(t,"/b/1/encoder/1/conv_module1/out_proj/Constant_4_output_0",PeelTensorType.Float,"5df4ef07efd65f4ef474f89aee807ba1d63f0e39fa35a019f395b4e3778db374");
        L.Require(t,"const_transpose_optimizer_token_52",PeelTensorType.Int64,"e92b80d2ee5ab0f63d286728dc9849450b7cf439c2c2718d3bac632a510fd50c",3);
        L.Require(t,"/b/3/encoder/2/norm/Constant_output_0",PeelTensorType.Float,"d88c86f15bbea365d658ad95a81d45367c465f7af6f7264fb077f01747ddc77d");
        L.Require(t,"/b/0/layers.0/norm/Constant_1_output_0",PeelTensorType.Float,"c34fde18c1b8ec18aa9dd952cdbbcce00cf0505358e6cfcce5a6fe795e1d019b");
    }

    internal static float[] Midpoint(PeelPinnedModelTensors t) => L.Floats(t,"b.encoders.4.encoder.layers.2.bypass_mid.bypass_scale","00dc3724d070c0c70e18201d8219ff989cc5c77b67fc40fd2b1adcf6dd8d2409",384);
    internal static float[] TerminalBias(PeelPinnedModelTensors t) => L.Floats(t,"b.encoders.4.encoder.layers.2.norm.bias","f768266c0c6244e0bdf470622e25b22acb8ab4ab7d131b6cda3ac3447d69e269",384);
    internal static float TerminalScale(PeelPinnedModelTensors t) => L.Floats(t,"/b/4/encoder/2/norm/Exp_output_0","3df7ddb9a5ea9538c59c2a56ab0268b363f83cf59661d5381b91586c5178d223")[0];
    internal static float[] TerminalBypass(PeelPinnedModelTensors t) => L.Floats(t,"b.encoders.4.encoder.layers.2.bypass.bypass_scale","fb6ed18e846e4bd960b99063b7f3c71442e8e714585d76ccb23af7ff4ff63117",384);
}

internal sealed partial class PeelFeedForward
{
    internal static PeelFeedForward LoadStage4Layer2Pinned(PeelPinnedModelTensors t,int node) => node switch
    {
        3614 => new(384,768,PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10293_quantized","onnx::MatMul_10293_zero_point",384,768,"4e22c62486ea28db73083587cb2e117b013599958838f444daf10e65aececf4b","f1fb49ab694ec408024854f5aef962dd17955030145fa19caa1c28770bd7ac17","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),
                L.Floats(t,"onnx::MatMul_10293_scale","39c8d50f02f99b1b7c76e07613cb908c7f32e43b8618f13950fdc582d9a3bcd6",768),
                L.Floats(t,"b.encoders.4.encoder.layers.2.feed_forward1.in_proj.bias","f78ab0715fc92b82490355abd0dd655cb2c46b36520fe800805f3e74f7a81cb6",768),
                PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10294_quantized","onnx::MatMul_10294_zero_point",768,384,"8174a0f77add5e3244fc5a6691bcd14549cdf383871fe81fc702f5aab711ee1a","945b49f35947b81a6e01a1d6c86ee1d956571bffc62f06c1b3b59144ef343ce3","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10294_scale","6981f12ccc53d537c20ae4a7bc61d71f80a1d58e5f82cda80f7e169c2604350d",384),
                L.Floats(t,"b.encoders.4.encoder.layers.2.feed_forward1.out_proj.bias","6238dc10bd1e65a8f2c86d4069503387292513543b7d50d84e5a2452d4e240f1",384)),
        3775 => new(384,1024,PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10309_quantized","onnx::MatMul_10309_zero_point",384,1024,"2949509444481988cd5a933386b58c1f54ae07c481b30187bc38b69517f8b649","c97a6d6b15a66cfe07ce2ad7e0d5ac6b2b05d2d993c5a73a997cd7d5ff7cb45f","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef"),
                L.Floats(t,"onnx::MatMul_10309_scale","dbb41cb1b37142cc14c16477235edf571f8d5b039772c1573e0868309155cd12",1024),
                L.Floats(t,"b.encoders.4.encoder.layers.2.feed_forward2.in_proj.bias","e738ae29df2143967fff9d3d361acfda46e3ffc7f3ab06bb2a3c1b8509118edf",1024),
                PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10310_quantized","onnx::MatMul_10310_zero_point",1024,384,"0906e71c23e00debb2405d3e376e27f4ed92c86690f7f8bc96b3d556c99c3700","e61412472e6c55d328c1a43dd058877ec3d5893d13dfa83b12b4fabde34ce1d3","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10310_scale","95221dc10aa85a21d400595bf0f791856c24dd287f2f3486293a876bf1cf4969",384),
                L.Floats(t,"b.encoders.4.encoder.layers.2.feed_forward2.out_proj.bias","e6cb445a3bab9a164b2234d109ec431e62c840a971c9516183560969efab90b4",384)),
        3843 => new(384,1280,PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10316_quantized","onnx::MatMul_10316_zero_point",384,1280,"eb000167ce5191337d0fbd99903952a30cace4c5ff41932f7ba2bb7f66bde254","0028518fbbd64b62321c368859e258b8d0fbb202010edfc81645490c314df3c1","bfe492baf731a0dbf6e1e050f5bc3fe8c1b049383194dcdf82f023bfa409f462"),
                L.Floats(t,"onnx::MatMul_10316_scale","1b99d82ad79545a9e8494693e5d04c843159f2292c684f46bed6bf003e0d4633",1280),
                L.Floats(t,"b.encoders.4.encoder.layers.2.feed_forward3.in_proj.bias","b59bf3a97c78b4a5b5d76829192220591d6bd7f94180e3e300198ab7207c76f3",1280),
                PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10317_quantized","onnx::MatMul_10317_zero_point",1280,384,"87e2d6fb60589672e01b58f86894630ba3b44d8715095230ab8828d3d613458f","5129759a09b0f3aece5e3c2999396137d17aed4a654edd6f73ff59691bdea57c","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10317_scale","d24eec9ffeb6a110ae8f2cc3809252b36286155ff815e05cf943c85a20618127",384),
                L.Floats(t,"b.encoders.4.encoder.layers.2.feed_forward3.out_proj.bias","e12e67a7928cf70ebf5e2eb0bacc1e48de36c68624386d22fc0c3a800bb18ab6",384)),
        _ => throw new ArgumentOutOfRangeException(nameof(node))
    };
}

internal sealed partial class PeelMidpointBypass
{
    internal static PeelMidpointBypass LoadStage4Layer2Pinned(PeelPinnedModelTensors t) =>
        new(3789,384,PeelStage4Layer2PinnedData.Midpoint(t));
}

internal sealed partial class PeelBlockTerminalNorm
{
    internal static PeelBlockTerminalNorm LoadStage4Layer2Pinned(PeelPinnedModelTensors t) =>
        new(3857,384,PeelStage4Layer2PinnedData.TerminalBias(t),PeelStage4Layer2PinnedData.TerminalScale(t),PeelStage4Layer2PinnedData.TerminalBypass(t));
}

internal sealed partial class PeelBlockFeedForwards
{
    internal static PeelBlockFeedForwards LoadStage4Layer2Pinned(PeelPinnedModelTensors t) =>
        new(3613,PeelFeedForward.LoadStage4Layer2Pinned(t,3614),PeelFeedForward.LoadStage4Layer2Pinned(t,3775),
            PeelFeedForward.LoadStage4Layer2Pinned(t,3843),PeelMidpointBypass.LoadStage4Layer2Pinned(t),PeelBlockTerminalNorm.LoadStage4Layer2Pinned(t));
}

internal sealed partial class PeelQueryKeyProjection
{
    internal static PeelQueryKeyProjection LoadStage4Layer2Pinned(PeelPinnedModelTensors t) =>
        new(384,4,PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10267_quantized","onnx::MatMul_10267_zero_point",384,272,"6edd648590b0547c09ab676799aab16941f5920a43e3d77d43ae2a2fd2b66576","c94d21953e3e6c72df93ca7c54387dc7effd95bcf309645c402a4ec5de0bfa50","e4d879a3407de578f579dfab4366fcea75a6649c683d9efe4f056f6505437574"),
                L.Floats(t,"onnx::MatMul_10267_scale","85cbb70a50fd383487d856d86bcda56c8f4677d686709a1c426c0ff963a84531",272),
                L.Floats(t,"b.encoders.4.encoder.layers.2.self_attn_weights.in_proj.bias","b407aecb7bf946a60e9be9adc6b83d63ccb94131ff299edcc72dba5590889e1a",272));
}

internal sealed partial class PeelCompactPositionalProjection
{
    internal static PeelCompactPositionalProjection LoadStage4Layer2Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank) =>
        new(bank,PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10286_quantized","onnx::MatMul_10286_zero_point",48,16,"2bc5be44f580a67b815bd11f71f7287ab4788c459db2d4a589baf8d34c624f16","4c8357616f98241d04c0e389965814dc16d23a1c62a3e1a94e926549fc2afb0f","374708fff7719dd5979ec875d56cd2286f6d3cf7ec317a3b25632aab28ec37bb"),L.Floats(t,"onnx::MatMul_10286_scale","cb951cf43bd6daaf0114b2af69d3595c8998ec6ac59317c2168f0a1addca2449",16));
}

internal sealed partial class PeelNonlinearAttention
{
    internal static PeelNonlinearAttention LoadStage4Layer2Pinned(PeelPinnedModelTensors t) =>
        new(384,PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10299_quantized","onnx::MatMul_10299_zero_point",384,864,"44eab157c735f764c47752e7211b81fb80ffb6c22d9169c90090a4d51c59ce3a","fb030e2d530aeb0ff02b4fadcb9d71828db43dc25c40e831251fb2aa814a5631","0ed9e26c3f1435e498beb2369bdf5a04a7fe4f0e302068ef2c308e1ff872b5f7"),
                L.Floats(t,"onnx::MatMul_10299_scale","d4afc699914e8302b427f3bc0279c1e4bbbff8001f192bcaacfa3ff86052c6d3",864),
                L.Floats(t,"b.encoders.4.encoder.layers.2.nonlin_attention.in_proj.bias","c8fcc6592dfcf38194cab09bb0d52315e4c1e5b47e5f305b63a25c6e39808d58",864),
                PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10303_quantized","onnx::MatMul_10303_zero_point",288,384,"c91edafcbeb58fe965fa0b6fafd9abb652808f7fcd28282d4440e2a9ff18a012","3a4410f109e1687f8ed8bd843d59817e55a7ef9aec75a621f428b901bb891d28","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10303_scale","5d8225625bbcbb09c2bcd1b16825f36e2b7701f83c23a9924d75a243f6b5e935",384),
                L.Floats(t,"b.encoders.4.encoder.layers.2.nonlin_attention.out_proj.bias","62466cb3e38bac60fa65435c2101e3a723f3c95232f7d7f5a33ba566f79ef06f",384));
}

internal sealed partial class PeelStandardAttention
{
    internal static PeelStandardAttention LoadStage4Layer2Pinned(PeelPinnedModelTensors t,int branch) => branch switch
    {
        0 => new(384,PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10304_quantized","onnx::MatMul_10304_zero_point",384,48,"da73242bb2c14f0cd340868b226847455e11129d26842bb98eee3ec670ea560c","655d0b7e9e6fa85132284d401710dbc88c216584f37af15caf61de4656febd14","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),
                L.Floats(t,"onnx::MatMul_10304_scale","0f2f7975ee4810103d7c7aaebd1c1f18e81e30d909c8f329b5972d1069b7e7de",48),
                L.Floats(t,"b.encoders.4.encoder.layers.2.self_attn1.in_proj.bias","48bfd723efa48506714857b3b94013053d128e6210c8bebbc7b75f2c2cb94285",48),
                PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10306_quantized","onnx::MatMul_10306_zero_point",48,384,"b6f81be2dad080178ddfad5f8914ac5b262f9655f6b0383f43aaf975583d6c03","10646528385e0f228ad91d8075bc6a68ade2bc779adb52c6b802398b869e98ec","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10306_scale","a8a7ca7b83720a238ed3b99726ccb317f5290088f536e7685c623065a763b5de",384),
                L.Floats(t,"b.encoders.4.encoder.layers.2.self_attn1.out_proj.bias","e47ac6b0ee8655c0cb2a7f31ad941e3a0917a74ed5f6c85b49eceb8e9c6d81cb",384)),
        1 => new(384,PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10311_quantized","onnx::MatMul_10311_zero_point",384,48,"d9fa5815151bd6f29ec5ec8fb400d43b78b6e02830219ea7f70a0acf94883596","573a66035624c553ea93c6598d2621429663b63fac56f24ccdf1b09972302c8e","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),
                L.Floats(t,"onnx::MatMul_10311_scale","6d244d33ed7ee1d1ad733d390f89a54a0adcfd5f2a382e4e7e7e5315bc5d1808",48),
                L.Floats(t,"b.encoders.4.encoder.layers.2.self_attn2.in_proj.bias","78f548dfa2e080566794eda9dacfd67a68fab8606f536e0c4133448e8bf13f53",48),
                PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10313_quantized","onnx::MatMul_10313_zero_point",48,384,"fd328bf68c3fab27f814b8d64fb9c9bb146d0f1b34d39d2f69ef98635a19125d","f3bfe4ed849c94fa4f89ab07076436033674e77e35a96095bac6acd8635e313a","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10313_scale","78b45355fa16f8fb18946d3e669a45a35d0b54817e9deeb304c0aceb0f798668",384),
                L.Floats(t,"b.encoders.4.encoder.layers.2.self_attn2.out_proj.bias","284cec1fb8f360241c6b4588cfc96338aa1a9c436737ffb2250bd0a93c53d3f1",384)),
        _ => throw new ArgumentOutOfRangeException(nameof(branch))
    };
}

internal sealed partial class PeelConvAffine
{
    internal static PeelConvAffine LoadStage4Layer2Pinned(PeelPinnedModelTensors t,int node) => node switch
    {
        3745 => new(3745,384,768,PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10307_quantized","onnx::MatMul_10307_zero_point",384,768,"f49c101b2c25a765f48d1a40fdfeaf074e742d4357ade444afaa899676de274f","cf1556a146059004fb5485ae4e5c19dad8eb51cf68da702cd57b3706241e3eaa","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),
                L.Floats(t,"onnx::MatMul_10307_scale","412113bec5373a08d0f1770aba3d7b18d14575d77e4a50ccf929d8cabf03c595",768),
                L.Floats(t,"b.encoders.4.encoder.layers.2.conv_module1.in_proj.bias","dfea4d337a037577796c66080716117c308367294200bd6b3ea4bdaee5282592",768)),
        3772 => new(3772,384,384,PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10308_quantized","onnx::MatMul_10308_zero_point",384,384,"7877858e97e26f466570f5487c43f4e54006a28e4efee115e57e3e3597358377","406cec25b9b7a573854016696edc1f007e36cdc013c19262a412d56cdaf30c4b","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10308_scale","88b5358bf41f7d4caf2ddc9837b1e8ed0cd5571fa94419c1c31df9ee03cc7c73",384),
                L.Floats(t,"b.encoders.4.encoder.layers.2.conv_module1.out_proj.bias","aa6e04ec3c2ad8824b1dca3fcae964e8ca86ebf83f8aa1a78b71e339441a3a54",384)),
        3813 => new(3813,384,768,PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10314_quantized","onnx::MatMul_10314_zero_point",384,768,"3a5502414c154f5992f0ca3c551734c73c926dae934fa1052e1798726edfc552","ff6811b620492c49bc22ff5537c7770317d9284468795d0a011de1799959eaa4","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),
                L.Floats(t,"onnx::MatMul_10314_scale","f697d1e5d552d69c0b94345f1761723b19e6ba47a7bf4658b9e0633ca48bb729",768),
                L.Floats(t,"b.encoders.4.encoder.layers.2.conv_module2.in_proj.bias","b163123cc4ce5fad89fc3699b30ef87b16da4b84a849f60efbb40143370fe896",768)),
        3840 => new(3840,384,384,PeelStage4Layer2PinnedData.Matrix(t,"onnx::MatMul_10315_quantized","onnx::MatMul_10315_zero_point",384,384,"45aae83abf03708b4eb5345230380bb4f3ecf388416bae0a33da10e139328cdf","47388ab864239b36974f3c63c38f2a8cdb5016a1b31221ae39d346fa05f0077f","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10315_scale","04c762a2f1512623a1c6c2db8adaa7e631438899b234f5bbfb724ec253a45e21",384),
                L.Floats(t,"b.encoders.4.encoder.layers.2.conv_module2.out_proj.bias","296d90cab8acfce449f71d90a77d7f33bda74ad66c13f8928e3630a669f0c55f",384)),
        _ => throw new ArgumentOutOfRangeException(nameof(node))
    };
}

internal sealed partial class PeelDepthwise
{
    internal static PeelDepthwise LoadStage4Layer2Pinned(PeelPinnedModelTensors t,int node) => node switch
    {
        3761 => new(3761,384,15,L.Depthwise(t,"b.encoders.4.encoder.layers.2.conv_module1.depthwise_conv.weight",384,15,"b47ec94eb842a42044fb86c03ce87da63f511a2d084058f5b25552d2c785ccd4","79c81f01b39bb980e1fbfae88ceb138a1d418b805f5d5dff7d00ddc4f47dde46"),L.Floats(t,"b.encoders.4.encoder.layers.2.conv_module1.depthwise_conv.bias","698384585027928974ea479dcdd621e97cf9c65e9d2a601f51137b242a7aeaa7",384)),
        3829 => new(3829,384,15,L.Depthwise(t,"b.encoders.4.encoder.layers.2.conv_module2.depthwise_conv.weight",384,15,"216ab8f13492e885e48d232809952f6e3de0ccf8d40d4a190060da2c58cd78ef","9c845531587941b1a655bbb8d9e425d0229131c450109d0e3f87cdd11fceb47d"),L.Floats(t,"b.encoders.4.encoder.layers.2.conv_module2.depthwise_conv.bias","d5eeee5f739b32202da7b7e2f336f17cb589d57fbd694bcce547151351628df8",384)),
        _ => throw new ArgumentOutOfRangeException(nameof(node))
    };
}

internal sealed partial class PeelConvReferenceStage0
{
    internal static PeelConvReferenceStage0 LoadStage4Layer2Pinned(PeelPinnedModelTensors t,int branch) => branch switch
    {
        0 => new(384,15,PeelConvAffine.LoadStage4Layer2Pinned(t,3745),PeelConvAffine.LoadStage4Layer2Pinned(t,3772),
            PeelDepthwise.LoadStage4Layer2Pinned(t,3761),3745,3772,3761,3774),
        1 => new(384,15,PeelConvAffine.LoadStage4Layer2Pinned(t,3813),PeelConvAffine.LoadStage4Layer2Pinned(t,3840),
            PeelDepthwise.LoadStage4Layer2Pinned(t,3829),3813,3840,3829,3842),
        _ => throw new ArgumentOutOfRangeException(nameof(branch))
    };
}

internal sealed partial class PeelStage0AttentionConvLayer
{
    internal static PeelStage0AttentionConvLayer LoadStage4Layer2Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank) =>
        new(13,PeelQueryKeyProjection.LoadStage4Layer2Pinned(t),PeelCompactPositionalProjection.LoadStage4Layer2Pinned(t,bank),
            PeelNonlinearAttention.LoadStage4Layer2Pinned(t),PeelStandardAttention.LoadStage4Layer2Pinned(t,0),PeelStandardAttention.LoadStage4Layer2Pinned(t,1),
            PeelConvReferenceStage0.LoadStage4Layer2Pinned(t,0),PeelConvReferenceStage0.LoadStage4Layer2Pinned(t,1));
}

internal sealed partial class PeelStage4Layer2
{
    internal static PeelStage4Layer2 LoadPinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,
        out PeelBlockFeedForwards ff,out PeelStage0AttentionConvLayer ac)
    {
        PeelStage4Layer2PinnedData.VerifyConstants(t);
        ff=PeelBlockFeedForwards.LoadStage4Layer2Pinned(t);
        ac=PeelStage0AttentionConvLayer.LoadStage4Layer2Pinned(t,bank);
        return new(ff,ac);
    }
}
