using System;
using L = Needle.Experimental.Peel.PeelDirectTensorLayouts;

namespace Needle.Experimental.Peel;

internal static class PeelStage4Layer0PinnedData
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
        L.Require(t,"/b/0/encoder_pos/Constant_3_output_0",PeelTensorType.Int64,"16d8c07fae112708a8b62ce07de5eeefedae9be493f11ee679f393ea49a42511");
        L.Require(t,"/b/3/encoder/2/self_attn_weights/Constant_13_output_0",PeelTensorType.Int64,"7c9fa136d4413fa6173637e883b6998d32e1d675f88cddff9dcbcf331820f4b8",1);
        L.Require(t,"onnx::Gather_4673",PeelTensorType.Int64,"d86e8112f3c4c4442126f8e9f44f16867da487f29052bf91b810457db34209a4");
        L.Require(t,"/b/3/encoder/2/self_attn_weights/Constant_19_output_0",PeelTensorType.Int64,"f0a0278e4372459cca6159cd5e71cfee638302a7b9ca9b05c34181ac0a65ac5d",1);
        L.Require(t,"/b/1/encoder/1/self_attn_weights/Constant_8_output_0",PeelTensorType.Int64,"2e22fd435060cd5d3cf5e3ef39f79e198b35bd2c4af31974db36601b3a2f4c91",1);
        L.Require(t,"/b/Constant_10_output_0",PeelTensorType.Int64,"6a69a6cc7473a16302890cd2a9e93e347281f6ea0e1bb784e589753bed0b3324",1);
        L.Require(t,"/b/2/upsample/Constant_9_output_0",PeelTensorType.Int64,"12a3ae445661ce5dee78d0650d33362dec29c4f82af05e7e57fb595bbbacf0ca");
        L.Require(t,"/b/1/encoder/0/self_attn1/Constant_4_output_0",PeelTensorType.Int64,"35be322d094f9d154a8aba4733b8497f180353bd7ae7b0a15f90b586b549f28b");
        L.Require(t,"/b/1/encoder/1/self_attn_weights/Constant_15_output_0",PeelTensorType.Int64,"9d4ac218fb54041e3a70a8e14db1ea1af9f570f4842b4702ef9323f1ad8f0ec4",1);
        L.Require(t,"/b/1/encoder/0/self_attn_weights/Constant_4_output_0",PeelTensorType.Int64,"b1b0bee5378188f5250138bcce25855f2617f9c55b20b9628e13d367c47404a9",1);
        L.Require(t,"/b/5/encoder/1/self_attn_weights/Constant_36_output_0",PeelTensorType.Float,"00d709fdec706cdb4f4f76866422f556bed75c0f978f132a18bc5edb0408b0ad");
        L.Require(t,"const_transpose_optimizer_token_42",PeelTensorType.Int64,"e92b80d2ee5ab0f63d286728dc9849450b7cf439c2c2718d3bac632a510fd50c",3);
        L.Require(t,"/b/3/encoder/2/conv_module2/Constant_6_output_0",PeelTensorType.Float,"df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119");
        L.Require(t,"/b/1/encoder/1/conv_module1/out_proj/Constant_4_output_0",PeelTensorType.Float,"5df4ef07efd65f4ef474f89aee807ba1d63f0e39fa35a019f395b4e3778db374");
        L.Require(t,"const_transpose_optimizer_token_44",PeelTensorType.Int64,"e92b80d2ee5ab0f63d286728dc9849450b7cf439c2c2718d3bac632a510fd50c",3);
        L.Require(t,"/b/3/encoder/2/norm/Constant_output_0",PeelTensorType.Float,"d88c86f15bbea365d658ad95a81d45367c465f7af6f7264fb077f01747ddc77d");
        L.Require(t,"/b/0/layers.0/norm/Constant_1_output_0",PeelTensorType.Float,"c34fde18c1b8ec18aa9dd952cdbbcce00cf0505358e6cfcce5a6fe795e1d019b");
    }

    internal static float[] Midpoint(PeelPinnedModelTensors t) => L.Floats(t,"b.encoders.4.encoder.layers.0.bypass_mid.bypass_scale","ec91307f2d65ef708429271747014d5451584e6da593d48c304263b18a6eff34",384);
    internal static float[] TerminalBias(PeelPinnedModelTensors t) => L.Floats(t,"b.encoders.4.encoder.layers.0.norm.bias","522b1ce7af90311b1ddf2a63dbdf9d476e69d5584d7b3f78b7943ef291e68bec",384);
    internal static float TerminalScale(PeelPinnedModelTensors t) => L.Floats(t,"/b/4/encoder/0/norm/Exp_output_0","d25d306af36800ae47663750dc21e611884c5d923be20e2541f1ab97551ff64e")[0];
    internal static float[] TerminalBypass(PeelPinnedModelTensors t) => L.Floats(t,"b.encoders.4.encoder.layers.0.bypass.bypass_scale","ea7b499fc7d0ababa93bf5038bb4997a9b4b1ae237235f549e0e964038123c07",384);
}

internal sealed partial class PeelFeedForward
{
    internal static PeelFeedForward LoadStage4Layer0Pinned(PeelPinnedModelTensors t,int node) => node switch
    {
        3098 => new(384,768,PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10191_quantized","onnx::MatMul_10191_zero_point",384,768,"5f6fad6ccb793070c7c907a1c06f0972ad6e9496a5e22f3cb22b51ca1901e0d3","4384f721077506ea419fa2953209972d323f8beedb725ac15aec6456b2a401c4","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),
                L.Floats(t,"onnx::MatMul_10191_scale","0e03791a60b4d9ab1ab0fac169404bb503866d9916bc98b1f715b09e4bf05a63",768),
                L.Floats(t,"b.encoders.4.encoder.layers.0.feed_forward1.in_proj.bias","e8661c9089016723ad7cfd4375e36bb6f8febae999c8434b508fdae3ef9bd966",768),
                PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10192_quantized","onnx::MatMul_10192_zero_point",768,384,"9d6806ff644cfad76b6b3f6f985a410ef7b2e06f3b2f75c0f03f19b6f543ee4f","53baef7a3be2256950c8d63a57395ae873465b1f0551daebdeca2fca06c77a23","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10192_scale","43bacdb06eacf62cd780f1ac6c80b9fccc2e14efa3d220abed0f7f1298fc8f57",384),
                L.Floats(t,"b.encoders.4.encoder.layers.0.feed_forward1.out_proj.bias","61b3819de49aaba8a824fa92e4f5fa49ed80723a355308453064460f725f6734",384)),
        3269 => new(384,1024,PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10207_quantized","onnx::MatMul_10207_zero_point",384,1024,"1bb287e840f0701015ea9f7c5fdb5bf661588bfce2bc80a9fa03a34b53d22cd4","481478d53587c28c16cbe1d6cee8ce7b1577139f0baa390eeaca65254bb3801f","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef"),
                L.Floats(t,"onnx::MatMul_10207_scale","f212a31439624ba8e523b9d79e8c13d4e7de642a2050f301af651832eb7f746a",1024),
                L.Floats(t,"b.encoders.4.encoder.layers.0.feed_forward2.in_proj.bias","440d251b691780ec6ecb3c83eb4f6e560e37d1dd71114dda6dcc328b49711cc6",1024),
                PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10208_quantized","onnx::MatMul_10208_zero_point",1024,384,"806cbf6d683a03c5e324e6428bece20c8e556590a828e8a508019fda74607a04","648ad7786deb14616aa17ed6ac3fb872613b47db1712c532e6232876e12cee18","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10208_scale","3d6b515936f160d0ec9a8845be2adf65bbb5e349a0a400c35a6e628f0ab498aa",384),
                L.Floats(t,"b.encoders.4.encoder.layers.0.feed_forward2.out_proj.bias","3e8f7c0c8f8e64b510554f7509410f593eaa7c7c81e03731fad682ff9de871a4",384)),
        3337 => new(384,1280,PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10214_quantized","onnx::MatMul_10214_zero_point",384,1280,"cd5c31c7ae9c5d06d7cb4ade3c178c2878255210fa1072d8f1cbc0243ff87dcd","d7c46dd45be5e112920690c77e2cc02db19d4a25e25efbc7d2d2c1aca1aa008e","bfe492baf731a0dbf6e1e050f5bc3fe8c1b049383194dcdf82f023bfa409f462"),
                L.Floats(t,"onnx::MatMul_10214_scale","58477b0bd0e92afff9dd1756bd5a18537e3a21915bca175b5ebcdbd58bd588d5",1280),
                L.Floats(t,"b.encoders.4.encoder.layers.0.feed_forward3.in_proj.bias","caa76386976fd24aa2922fd4508677ed68dee83da1f79acc1a1cfd78fa3a2476",1280),
                PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10215_quantized","onnx::MatMul_10215_zero_point",1280,384,"662b459e77c20d7536be5295df9814ce4daec41ef544c4f7152438c064369f09","4fcac5e47b23e418bf5e585b866e362fd33bfb609f938773859c0ba3083799ca","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10215_scale","a5fe6d92c9641a544e1b8cf9c08a7e722fe83c14d07828493f29e0f3f9a35dea",384),
                L.Floats(t,"b.encoders.4.encoder.layers.0.feed_forward3.out_proj.bias","93b8baedf75e60246697f7b64703ee03cdd90d4ad8345df3e7b09ac6e5d8fd07",384)),
        _ => throw new ArgumentOutOfRangeException(nameof(node))
    };
}

internal sealed partial class PeelMidpointBypass
{
    internal static PeelMidpointBypass LoadStage4Layer0Pinned(PeelPinnedModelTensors t) =>
        new(3283,384,PeelStage4Layer0PinnedData.Midpoint(t));
}

internal sealed partial class PeelBlockTerminalNorm
{
    internal static PeelBlockTerminalNorm LoadStage4Layer0Pinned(PeelPinnedModelTensors t) =>
        new(3351,384,PeelStage4Layer0PinnedData.TerminalBias(t),PeelStage4Layer0PinnedData.TerminalScale(t),PeelStage4Layer0PinnedData.TerminalBypass(t));
}

internal sealed partial class PeelBlockFeedForwards
{
    internal static PeelBlockFeedForwards LoadStage4Layer0Pinned(PeelPinnedModelTensors t) =>
        new(3097,PeelFeedForward.LoadStage4Layer0Pinned(t,3098),PeelFeedForward.LoadStage4Layer0Pinned(t,3269),
            PeelFeedForward.LoadStage4Layer0Pinned(t,3337),PeelMidpointBypass.LoadStage4Layer0Pinned(t),PeelBlockTerminalNorm.LoadStage4Layer0Pinned(t));
}

internal sealed partial class PeelQueryKeyProjection
{
    internal static PeelQueryKeyProjection LoadStage4Layer0Pinned(PeelPinnedModelTensors t) =>
        new(384,4,PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10165_quantized","onnx::MatMul_10165_zero_point",384,272,"87f8541627dbc09424b37f73fa5f930785a9eb04cdf6bb8880dde4ec73d845ed","51e142ee89a6edeb80d09a9b5e8ef153e4e9cfd90661515b1782d1d9caf22864","e4d879a3407de578f579dfab4366fcea75a6649c683d9efe4f056f6505437574"),
                L.Floats(t,"onnx::MatMul_10165_scale","722a78e27d8d8082d10d46325920e74d69d74a6f9db6ecf57296f856c2205aef",272),
                L.Floats(t,"b.encoders.4.encoder.layers.0.self_attn_weights.in_proj.bias","a963a275445c1a6f616400bf1fec57a7bb9bfbe788b7ff24fd1e578bb259da47",272));
}

internal sealed partial class PeelCompactPositionalProjection
{
    internal static PeelCompactPositionalProjection LoadStage4Layer0Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank) =>
        new(bank,PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10184_quantized","onnx::MatMul_10184_zero_point",48,16,"25b7dc4eaa3a4265d1e9ffddf04fa07272939c0fd7d72a9f765abb8465b5dc46","3daf1a10f48f00331a3416649502ebce69179af9035668bdcefc82ec90b764a2","374708fff7719dd5979ec875d56cd2286f6d3cf7ec317a3b25632aab28ec37bb"),L.Floats(t,"onnx::MatMul_10184_scale","2cdad5aef5d7b788c2b5245e0cbe4b62e8207b7cba5c8f3de8801770c1ad4335",16));
}

internal sealed partial class PeelNonlinearAttention
{
    internal static PeelNonlinearAttention LoadStage4Layer0Pinned(PeelPinnedModelTensors t) =>
        new(384,PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10197_quantized","onnx::MatMul_10197_zero_point",384,864,"4c9e368008a043edb2bfa38f032a3d8308c669d3b374b568886cfbe7f0a11385","43a43587527d1996bd877fa658b5b7b66fb568496722db87bcb88fa00c3f0492","0ed9e26c3f1435e498beb2369bdf5a04a7fe4f0e302068ef2c308e1ff872b5f7"),
                L.Floats(t,"onnx::MatMul_10197_scale","034153c9136189ced1bcfb4090a4673ad7db1fe9a7d429b9168efe43e25192c9",864),
                L.Floats(t,"b.encoders.4.encoder.layers.0.nonlin_attention.in_proj.bias","aa309e6856bc8517edd90bea6c03566fff2c2bf57fc460a4a34c9f68d428ce1c",864),
                PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10201_quantized","onnx::MatMul_10201_zero_point",288,384,"1aa9eae98ee21590564d3a05a01c76b07ea42e01b316ab825839ff7710f51604","8149f404fed88b0627ece006e76b31980b844c601ad210c2c322271a5085dcc6","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10201_scale","01beb93a180cd491f0575d3cb4a7f54c7a57fad638cf6dda67c0f77347061bca",384),
                L.Floats(t,"b.encoders.4.encoder.layers.0.nonlin_attention.out_proj.bias","f4a8fd3ace5c230a525336f44d9d13d48461a74687f5173f881d705fdf89d424",384));
}

internal sealed partial class PeelStandardAttention
{
    internal static PeelStandardAttention LoadStage4Layer0Pinned(PeelPinnedModelTensors t,int branch) => branch switch
    {
        0 => new(384,PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10202_quantized","onnx::MatMul_10202_zero_point",384,48,"1290967f3d63ea3ee0d67b61fd8c85d2d9ce97ed0b89d3856a1d9fd13c130f2f","a7959cec514a4e51b5a93db0e1378fad2a9ed14f21da7625da984126f1132c90","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),
                L.Floats(t,"onnx::MatMul_10202_scale","351c09bdc6fb5317b55989d00a87f42811fa804026b1a7c214da2f169fcc02ba",48),
                L.Floats(t,"b.encoders.4.encoder.layers.0.self_attn1.in_proj.bias","9373e0ff06f15490f978854f98bd5228fcfcf757e0406b8997caaf508e5e0d9d",48),
                PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10204_quantized","onnx::MatMul_10204_zero_point",48,384,"6300d1e3a36293b68b2454404cfeb6ad192d523f8bb3df0d9669a7ba8902ee2c","0f8bee1b1004deae74501a1979b0ee278bf9122f34338ef74ed0c508ec557aa6","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10204_scale","0360a1a4f738773ef778df2cdf9cef2c2d55e1010b43d03f5a167de63e9c2331",384),
                L.Floats(t,"b.encoders.4.encoder.layers.0.self_attn1.out_proj.bias","7c46873791a356d5ecfebc6588e19a3be5511beb8dfff384d5f164e23d59b266",384)),
        1 => new(384,PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10209_quantized","onnx::MatMul_10209_zero_point",384,48,"108b1f8b49a33fb628f815e9e5f103922485b395686147d723e6ee4640a1325f","7b8ec606c8063bb59139a651efb3a0d7597c70f2a04c712926dd6dde9116dca4","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),
                L.Floats(t,"onnx::MatMul_10209_scale","c93048d7b0a33c482300e4e5f0afe29902c07e416794f7c893193b92c223dc80",48),
                L.Floats(t,"b.encoders.4.encoder.layers.0.self_attn2.in_proj.bias","531ae48132c40ff5c88bb399a7986947d73db395a0d1b44fb81bfa032328f459",48),
                PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10211_quantized","onnx::MatMul_10211_zero_point",48,384,"c4a5beb223ba90867473bf5167155b67dc51ee3fb2a04b90239700e18251587e","776f4170b0d4348281731ee56dbdb2d2b9257a2a6371b1edec24e0162ae8e5ba","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10211_scale","f46e64414d5c2748111e6e1cd2c40fc0b2112fe1e45b695dde29bca645968b8a",384),
                L.Floats(t,"b.encoders.4.encoder.layers.0.self_attn2.out_proj.bias","c30b9856c6c97b53642720f71548644d76c94b3a6eaafab0f336c78c000d9523",384)),
        _ => throw new ArgumentOutOfRangeException(nameof(branch))
    };
}

internal sealed partial class PeelConvAffine
{
    internal static PeelConvAffine LoadStage4Layer0Pinned(PeelPinnedModelTensors t,int node) => node switch
    {
        3239 => new(3239,384,768,PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10205_quantized","onnx::MatMul_10205_zero_point",384,768,"2b780bc229896d917289a3719518b0b036fd5aba300265263cdbbcbaa0d9d13c","8e24313c946d678044af67a4c632152c33e15dd5c7b1e492ebc4060c5d13ba80","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),
                L.Floats(t,"onnx::MatMul_10205_scale","fc2f5518dedec26396decc6b2b859af72b8e192925ab969307f91e1e72a049b1",768),
                L.Floats(t,"b.encoders.4.encoder.layers.0.conv_module1.in_proj.bias","9407faa51cfa0f4a3cb3060cebfa7cec6d87f891f20358187933d56464058388",768)),
        3266 => new(3266,384,384,PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10206_quantized","onnx::MatMul_10206_zero_point",384,384,"36b068c593d36aafdfee20520efd4abd912407f9c7303dd752a77374b2df57b8","b9b3c1f47a3968cc24ddac2d390088452a11361edd758189c0ec079127676544","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10206_scale","e4aef1b4e922f7a5ef96a73f8ee15e9e1f8ef96495c068f980592376be0ea1bc",384),
                L.Floats(t,"b.encoders.4.encoder.layers.0.conv_module1.out_proj.bias","21c979030e63e419d285c73927a2f802b0061f9507570dfd75736f9958ed1914",384)),
        3307 => new(3307,384,768,PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10212_quantized","onnx::MatMul_10212_zero_point",384,768,"ea3d96fe23a323b5eff56cc13cd8dd9533c0453631628b3a270e02be9d3c1438","a002acb2c7d39d03e7ed6e674de1d18738d63700b1d5e171b6d9979a503fdb37","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),
                L.Floats(t,"onnx::MatMul_10212_scale","732a57ca91b080aef14a6927fa6eab9a1b74ad8a06b723668ca6da221031655a",768),
                L.Floats(t,"b.encoders.4.encoder.layers.0.conv_module2.in_proj.bias","232303be09a4493e134fb38b34b1f40b5094b07b0c94d5e1226e36a992f84c0c",768)),
        3334 => new(3334,384,384,PeelStage4Layer0PinnedData.Matrix(t,"onnx::MatMul_10213_quantized","onnx::MatMul_10213_zero_point",384,384,"d8b0b6a3f1b0c063b3bbb49961967deaa8fcb0a9cdecf774ed9c19596c46def2","15f3d9582a5bef774aacc5abc1865cc124a0839fe9ed03a76ff7dcb6085d7e00","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10213_scale","cbd2f48f8a45a14f3a74ce659be872217e2d42caae15061419b0f3806479e768",384),
                L.Floats(t,"b.encoders.4.encoder.layers.0.conv_module2.out_proj.bias","0d2cc0d62e49cf3051a8485ae0dd135d2af4b24dbfc9471be5bf2476e7ea29a3",384)),
        _ => throw new ArgumentOutOfRangeException(nameof(node))
    };
}

internal sealed partial class PeelDepthwise
{
    internal static PeelDepthwise LoadStage4Layer0Pinned(PeelPinnedModelTensors t,int node) => node switch
    {
        3255 => new(3255,384,15,L.Depthwise(t,"b.encoders.4.encoder.layers.0.conv_module1.depthwise_conv.weight",384,15,"a80dc9ca15b8c966524fe00ce2732b574572951b3a6eeafe468ce2b39e540925","9adad43c3f5f57b24dd79948edbd1321dac698ea91fe9f0cbd73edf18c416d6c"),L.Floats(t,"b.encoders.4.encoder.layers.0.conv_module1.depthwise_conv.bias","afe829cddf4831458fb50c675ed8d362755f19d3ee15228b820e53ca499f20ae",384)),
        3323 => new(3323,384,15,L.Depthwise(t,"b.encoders.4.encoder.layers.0.conv_module2.depthwise_conv.weight",384,15,"e9e77caa17006c17bb61feb6e81cb568ec88d20dfdb31a4c17b0b029529ad6e1","de9d88b45ecbfc4227361cd56e767574e12a9ea3937a468d0d2f606fccacd725"),L.Floats(t,"b.encoders.4.encoder.layers.0.conv_module2.depthwise_conv.bias","37e1703ab95cf4bc2e2a41c35d56196a5f8ec0040f642a60fbf737748eb43f5b",384)),
        _ => throw new ArgumentOutOfRangeException(nameof(node))
    };
}

internal sealed partial class PeelConvReferenceStage0
{
    internal static PeelConvReferenceStage0 LoadStage4Layer0Pinned(PeelPinnedModelTensors t,int branch) => branch switch
    {
        0 => new(384,15,PeelConvAffine.LoadStage4Layer0Pinned(t,3239),PeelConvAffine.LoadStage4Layer0Pinned(t,3266),
            PeelDepthwise.LoadStage4Layer0Pinned(t,3255),3239,3266,3255,3268),
        1 => new(384,15,PeelConvAffine.LoadStage4Layer0Pinned(t,3307),PeelConvAffine.LoadStage4Layer0Pinned(t,3334),
            PeelDepthwise.LoadStage4Layer0Pinned(t,3323),3307,3334,3323,3336),
        _ => throw new ArgumentOutOfRangeException(nameof(branch))
    };
}

internal sealed partial class PeelStage0AttentionConvLayer
{
    internal static PeelStage0AttentionConvLayer LoadStage4Layer0Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank) =>
        new(11,PeelQueryKeyProjection.LoadStage4Layer0Pinned(t),PeelCompactPositionalProjection.LoadStage4Layer0Pinned(t,bank),
            PeelNonlinearAttention.LoadStage4Layer0Pinned(t),PeelStandardAttention.LoadStage4Layer0Pinned(t,0),PeelStandardAttention.LoadStage4Layer0Pinned(t,1),
            PeelConvReferenceStage0.LoadStage4Layer0Pinned(t,0),PeelConvReferenceStage0.LoadStage4Layer0Pinned(t,1));
}

internal sealed partial class PeelStage4Layer0
{
    internal static PeelStage4Layer0 LoadPinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,
        out PeelBlockFeedForwards ff,out PeelStage0AttentionConvLayer ac)
    {
        PeelStage4Layer0PinnedData.VerifyConstants(t);
        ff=PeelBlockFeedForwards.LoadStage4Layer0Pinned(t);
        ac=PeelStage0AttentionConvLayer.LoadStage4Layer0Pinned(t,bank);
        return new(ff,ac);
    }
}
