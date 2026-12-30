using System;
using L = Needle.Experimental.Peel.PeelDirectTensorLayouts;

namespace Needle.Experimental.Peel;

internal static class PeelStage4Layer1PinnedData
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
        L.Require(t,"const_transpose_optimizer_token_46",PeelTensorType.Int64,"e92b80d2ee5ab0f63d286728dc9849450b7cf439c2c2718d3bac632a510fd50c",3);
        L.Require(t,"/b/3/encoder/2/conv_module2/Constant_6_output_0",PeelTensorType.Float,"df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119");
        L.Require(t,"/b/1/encoder/1/conv_module1/out_proj/Constant_4_output_0",PeelTensorType.Float,"5df4ef07efd65f4ef474f89aee807ba1d63f0e39fa35a019f395b4e3778db374");
        L.Require(t,"const_transpose_optimizer_token_48",PeelTensorType.Int64,"e92b80d2ee5ab0f63d286728dc9849450b7cf439c2c2718d3bac632a510fd50c",3);
        L.Require(t,"/b/3/encoder/2/norm/Constant_output_0",PeelTensorType.Float,"d88c86f15bbea365d658ad95a81d45367c465f7af6f7264fb077f01747ddc77d");
        L.Require(t,"/b/0/layers.0/norm/Constant_1_output_0",PeelTensorType.Float,"c34fde18c1b8ec18aa9dd952cdbbcce00cf0505358e6cfcce5a6fe795e1d019b");
    }

    internal static float[] Midpoint(PeelPinnedModelTensors t) => L.Floats(t,"b.encoders.4.encoder.layers.1.bypass_mid.bypass_scale","a4684f5bf7ba3f165fb62703e19fa1b3e8b5b9ee1d68b9418cfed06b61175ab4",384);
    internal static float[] TerminalBias(PeelPinnedModelTensors t) => L.Floats(t,"b.encoders.4.encoder.layers.1.norm.bias","cd7719bc6425f8cd91f60a2580b672d3534266c9db99a6182b9f2664899a3da0",384);
    internal static float TerminalScale(PeelPinnedModelTensors t) => L.Floats(t,"/b/4/encoder/1/norm/Exp_output_0","a1a50bbf9f248018007175dccb59964c1e0b9bfda13bd2931d8d53bc89f22f9c")[0];
    internal static float[] TerminalBypass(PeelPinnedModelTensors t) => L.Floats(t,"b.encoders.4.encoder.layers.1.bypass.bypass_scale","037b66aa7304c3b9833315ef6d8f15347a2522e962403817fccb9602b6023c5e",384);
}

internal sealed partial class PeelFeedForward
{
    internal static PeelFeedForward LoadStage4Layer1Pinned(PeelPinnedModelTensors t,int node) => node switch
    {
        3361 => new(384,768,PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10242_quantized","onnx::MatMul_10242_zero_point",384,768,"d2d36c462b08174a5beb6ab0c0e88102c33816163a7969bda984a9e05810bb57","a78b13ccd9e95a6de55b8183c268c2ad9d76a0c11e078fdcefe827d4d96365d0","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),
                L.Floats(t,"onnx::MatMul_10242_scale","62d5d16b1d3b403748a44d6276b254a84c25e1b6102a1cb48c53291c084ce462",768),
                L.Floats(t,"b.encoders.4.encoder.layers.1.feed_forward1.in_proj.bias","2347ad6b988f2aecd70ddf21700d0f029dd312d75a7cfe0665e2369acaf80717",768),
                PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10243_quantized","onnx::MatMul_10243_zero_point",768,384,"a5d6746e5913cfb910371b889acf8ac032061b69dd60d3594d27d1777d824dfb","5cec8c6578547c752e9751eb314e2a75705baa914aa1853ae2865352c2897d74","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10243_scale","9c2bf3e35628d8a77268746e31016c0fb8cf5cc4b538954fcecaeb98227b8cf8",384),
                L.Floats(t,"b.encoders.4.encoder.layers.1.feed_forward1.out_proj.bias","e29b5dee34a7776e10fa8700eab88588e39ec073cd660b246737de4338c69a7c",384)),
        3522 => new(384,1024,PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10258_quantized","onnx::MatMul_10258_zero_point",384,1024,"9b34ea1c81236b9217e14eee57b72926c2c4ef470027f734ffdcc6605c74cb27","a31f054e687379dd9a90fc8667649741b40bb4cc60d62a9503a09473f4570c04","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef"),
                L.Floats(t,"onnx::MatMul_10258_scale","b76f5e98e5397f9d410624da6eecb6822140d9fdc2f857c5bec192a58cac41c8",1024),
                L.Floats(t,"b.encoders.4.encoder.layers.1.feed_forward2.in_proj.bias","b98cb43c4ef2fb4152f4070764c02299d26838f58bedcc8f124d1fea624de77e",1024),
                PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10259_quantized","onnx::MatMul_10259_zero_point",1024,384,"5301570b8254f32696e7da965aa3623961149fe695309d7e4401184880685220","7f827e32b08792c892da4a5afff360b0998f206bf39e987560ee254ed3c665b0","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10259_scale","bcc792e50b2f033555a31b7e692b083eff3e33ff6f15072ae0b01755577c9087",384),
                L.Floats(t,"b.encoders.4.encoder.layers.1.feed_forward2.out_proj.bias","20d8d6998056572b058c901c1664e23c371e79b9cf092c85ecc9648fd27fb097",384)),
        3590 => new(384,1280,PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10265_quantized","onnx::MatMul_10265_zero_point",384,1280,"069672f590814e9bae5204c922c052b589de049310ac724c17c1fece4f3a9086","35d52b03e2044a57d74568046bf5b7453cb7e3d80ea96aeef827b1cccedca4ea","bfe492baf731a0dbf6e1e050f5bc3fe8c1b049383194dcdf82f023bfa409f462"),
                L.Floats(t,"onnx::MatMul_10265_scale","d6e3907d64f27d19367faebf9949ce14e49a854920869f135a121b8afeb67006",1280),
                L.Floats(t,"b.encoders.4.encoder.layers.1.feed_forward3.in_proj.bias","06b6a642d3da27692e1a2817db39b47facbccec187a0ee2415d1580bfdb2cdb6",1280),
                PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10266_quantized","onnx::MatMul_10266_zero_point",1280,384,"cb024ad4e7347abeb734c4af4a937603b2f0a4b736e36c2c200ba165d914998d","0ad81f86f4050de8fb730249a9b99f2ad0ff7bcc17ed3a5ccf833cc2edb3ce06","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10266_scale","91dc3d7fff37793d4173d9f37701cba2a3f85b8f980312ca576fe01ead1dd9be",384),
                L.Floats(t,"b.encoders.4.encoder.layers.1.feed_forward3.out_proj.bias","3c065d6c0fdfbb92b325afe17717c1c3859203a43ade853628ee01364eeb9087",384)),
        _ => throw new ArgumentOutOfRangeException(nameof(node))
    };
}

internal sealed partial class PeelMidpointBypass
{
    internal static PeelMidpointBypass LoadStage4Layer1Pinned(PeelPinnedModelTensors t) =>
        new(3536,384,PeelStage4Layer1PinnedData.Midpoint(t));
}

internal sealed partial class PeelBlockTerminalNorm
{
    internal static PeelBlockTerminalNorm LoadStage4Layer1Pinned(PeelPinnedModelTensors t) =>
        new(3604,384,PeelStage4Layer1PinnedData.TerminalBias(t),PeelStage4Layer1PinnedData.TerminalScale(t),PeelStage4Layer1PinnedData.TerminalBypass(t));
}

internal sealed partial class PeelBlockFeedForwards
{
    internal static PeelBlockFeedForwards LoadStage4Layer1Pinned(PeelPinnedModelTensors t) =>
        new(3360,PeelFeedForward.LoadStage4Layer1Pinned(t,3361),PeelFeedForward.LoadStage4Layer1Pinned(t,3522),
            PeelFeedForward.LoadStage4Layer1Pinned(t,3590),PeelMidpointBypass.LoadStage4Layer1Pinned(t),PeelBlockTerminalNorm.LoadStage4Layer1Pinned(t));
}

internal sealed partial class PeelQueryKeyProjection
{
    internal static PeelQueryKeyProjection LoadStage4Layer1Pinned(PeelPinnedModelTensors t) =>
        new(384,4,PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10216_quantized","onnx::MatMul_10216_zero_point",384,272,"13e017d23c6a6343e8811a0ac54af43d29801619b414ad213a46af83ea971658","067124f421dd0455be549ef29cadd084965e29615659154739cd6b28bb38c57e","e4d879a3407de578f579dfab4366fcea75a6649c683d9efe4f056f6505437574"),
                L.Floats(t,"onnx::MatMul_10216_scale","f65b5e20a1d062983e605d501fce75b6ddf141ab51f327a9179338d21e0ea26b",272),
                L.Floats(t,"b.encoders.4.encoder.layers.1.self_attn_weights.in_proj.bias","4caeccc4e570a5f45f1c0e927477371d52029e97feb7cbeccc3ea5dde5c311d3",272));
}

internal sealed partial class PeelCompactPositionalProjection
{
    internal static PeelCompactPositionalProjection LoadStage4Layer1Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank) =>
        new(bank,PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10235_quantized","onnx::MatMul_10235_zero_point",48,16,"e7efcec6b200f405fa047fdeb5a370baa5d7880e1633af071e92b41d9d6af4a2","5ef9509c914e031ffa019a59c919590c0d3a2fc5233f8a12e8f43a755d30712b","374708fff7719dd5979ec875d56cd2286f6d3cf7ec317a3b25632aab28ec37bb"),L.Floats(t,"onnx::MatMul_10235_scale","f97615983f4ec8808a31d8bdba3197c1f0a94675235acfa782b3e7d94f57d13c",16));
}

internal sealed partial class PeelNonlinearAttention
{
    internal static PeelNonlinearAttention LoadStage4Layer1Pinned(PeelPinnedModelTensors t) =>
        new(384,PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10248_quantized","onnx::MatMul_10248_zero_point",384,864,"abc4d2456b2294efa835bd92582ce3d098d91a21326d596d962890bcc333e35f","ef11afdf1be565ea7993d5724a08adf7efc67e914e1ed128ced9c8b90aa3e0b6","0ed9e26c3f1435e498beb2369bdf5a04a7fe4f0e302068ef2c308e1ff872b5f7"),
                L.Floats(t,"onnx::MatMul_10248_scale","6193f41db4a8ef70df235b4d8a81b59c76fe5606b743ae404b94ce0a7f52af7e",864),
                L.Floats(t,"b.encoders.4.encoder.layers.1.nonlin_attention.in_proj.bias","1ccdd6878629f048a89e5ab084899d7d9dcc621a7baddb2c7bf36522f5834d13",864),
                PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10252_quantized","onnx::MatMul_10252_zero_point",288,384,"8e6ee99c6d13817e9d59c3bf4cb319ed6a43a17265e200da0d4cdf8443665765","5c7bb5d0a9ca25fb3bfbbe99f79bb524dcf59798b834486b78e7ebaca17b35e5","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10252_scale","e9e186b110decfd25c8525c9a821cf0e08f05d288765ae701da037bc6461ab2c",384),
                L.Floats(t,"b.encoders.4.encoder.layers.1.nonlin_attention.out_proj.bias","b4f9ad40f88f09c8d509dbd236bc804eb7ce9cee3b2ead3cfe63b2880b9807ea",384));
}

internal sealed partial class PeelStandardAttention
{
    internal static PeelStandardAttention LoadStage4Layer1Pinned(PeelPinnedModelTensors t,int branch) => branch switch
    {
        0 => new(384,PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10253_quantized","onnx::MatMul_10253_zero_point",384,48,"4dfdcce23d67176a683d0cb002bd4ab2a3d37d77172d3d2e1142dca3e16d8881","77427f517f395dcb792b3cfcecca81815e43de17698d04311a21fca5a0e6ce30","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),
                L.Floats(t,"onnx::MatMul_10253_scale","cefddc2da7c66a450c95324d4e68ebbc00a358d83fa929de3e0351ea31119e7c",48),
                L.Floats(t,"b.encoders.4.encoder.layers.1.self_attn1.in_proj.bias","535ada81ad14b4d7e442fe2421a90991a8c11514a09255b282046b9d45186dad",48),
                PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10255_quantized","onnx::MatMul_10255_zero_point",48,384,"d09ff8147299a5c51a8b9505f24092f471bc9c8ba95e1562976565ae465c0efc","a36df23aba8c22c0fed3585567ad383aa593ad394da8203c4c885c7ce6935ab7","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10255_scale","179b6c2afda426d9c7979e042787878a562350834df0b587b22b2fe1c128fca6",384),
                L.Floats(t,"b.encoders.4.encoder.layers.1.self_attn1.out_proj.bias","303e39f6116c9df62218aae937bd8d939ccdc6e369c168c630061f3d161bac15",384)),
        1 => new(384,PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10260_quantized","onnx::MatMul_10260_zero_point",384,48,"f2ffdf933faaa5da780f6b0c95b60292ebdebb4042f5980500ee4ed730002b48","c988ef0e69b5b19cb842306fc0d828a7ed099950651975cddf5a8bb0f7fd15d9","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),
                L.Floats(t,"onnx::MatMul_10260_scale","9ad87d211e6058326ec6eb3434b306f0259bf2f0abc8ff5ab2a3297310ce616e",48),
                L.Floats(t,"b.encoders.4.encoder.layers.1.self_attn2.in_proj.bias","733c18b225ecb9d32fecf6001d330c4a1410941e6f6085f7d93c7b97e2b84962",48),
                PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10262_quantized","onnx::MatMul_10262_zero_point",48,384,"c16e2a57ba022362e469dd3a4182dde01157a38dd000213c2c6d01610262cbdc","11d5de682df78fd29ac5b9a28fea5c4b7e93540c76df2038dd0cb030bab701d7","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10262_scale","8acca7d12acb44c2f8b990bd8cf7fa34154cbc9143f4a2cc53ed4647fcef6286",384),
                L.Floats(t,"b.encoders.4.encoder.layers.1.self_attn2.out_proj.bias","64087cae982e8706fa2e22645b8775cd4cd39bb3156251b2c1cdd7a04ea2d647",384)),
        _ => throw new ArgumentOutOfRangeException(nameof(branch))
    };
}

internal sealed partial class PeelConvAffine
{
    internal static PeelConvAffine LoadStage4Layer1Pinned(PeelPinnedModelTensors t,int node) => node switch
    {
        3492 => new(3492,384,768,PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10256_quantized","onnx::MatMul_10256_zero_point",384,768,"5831f1d2c60d757fbc8556701e574ca58ff5d6e8899f8146142c24a2ee482fec","cf43c4c90ceeef34e057d100839389c327cbba92f28e10eae41448f20d4654d0","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),
                L.Floats(t,"onnx::MatMul_10256_scale","bcfc9c662f212c2d0466bfa27d704e98ebc31b9735254cc860a83286cdaa7da2",768),
                L.Floats(t,"b.encoders.4.encoder.layers.1.conv_module1.in_proj.bias","14ce6d463534c2dfa55b948bd227a1501e91c4ba994a3bbb58854beea32f4d2e",768)),
        3519 => new(3519,384,384,PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10257_quantized","onnx::MatMul_10257_zero_point",384,384,"975afe63443b5debebdb5a28edb0e89bb072e0fcb294aaf74f6009c2973ad6a5","f3bf3b8771623afa011e3e7f698ecabf6515e88e22633dfafe06985047a8b739","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10257_scale","4fc5be74f4db8f8c4b423bcda6f0772d9e8d418adec08ee54b1523f44cb23242",384),
                L.Floats(t,"b.encoders.4.encoder.layers.1.conv_module1.out_proj.bias","4ab678cb210d3004979eb9af2901664ecccce62cbeea0a17c5097cbc24869b02",384)),
        3560 => new(3560,384,768,PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10263_quantized","onnx::MatMul_10263_zero_point",384,768,"8aac2ccd55f38b47abb6e2b9e1824e296ed2b7ebdb33143fbe1bfa38af920ebc","13edc5770bc57ed048c5936885694a83d6e930bd3aff5044fa6dcf3ae28b37ed","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),
                L.Floats(t,"onnx::MatMul_10263_scale","aa87275aeaae4b91012678f05eea3237962271a2586475a5ce36d7ea13b2f74d",768),
                L.Floats(t,"b.encoders.4.encoder.layers.1.conv_module2.in_proj.bias","bb8ff3d1f183a31fdb2dc9d53eeb761f11b79a3fcd7c19085f79a97b40cd2ee1",768)),
        3587 => new(3587,384,384,PeelStage4Layer1PinnedData.Matrix(t,"onnx::MatMul_10264_quantized","onnx::MatMul_10264_zero_point",384,384,"436d86e775e4fae02d11652787c4f56ffac11a0cf7bbeddc538faf38db3b0b51","782e7a7aede3daca11371d1934c6f01910be3adde81653d02189b2a66a7d74a9","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),
                L.Floats(t,"onnx::MatMul_10264_scale","bd6f650efbde17ac8c061eec7260e6d1e3c9d57c8ca1984b166030d74d3dceff",384),
                L.Floats(t,"b.encoders.4.encoder.layers.1.conv_module2.out_proj.bias","ee8da619cbf34b57683ebe3907b26fae23e177c332b565e9c0a2d417ce1303a3",384)),
        _ => throw new ArgumentOutOfRangeException(nameof(node))
    };
}

internal sealed partial class PeelDepthwise
{
    internal static PeelDepthwise LoadStage4Layer1Pinned(PeelPinnedModelTensors t,int node) => node switch
    {
        3508 => new(3508,384,15,L.Depthwise(t,"b.encoders.4.encoder.layers.1.conv_module1.depthwise_conv.weight",384,15,"a3f1b4afc5d8bb5f09865651e891177e6618462b851895cbe6270cfd3705cc42","e38b5f5b4196aad19fe6612249308717bdbf3e3a8fca035f608272ab70f9ffc4"),L.Floats(t,"b.encoders.4.encoder.layers.1.conv_module1.depthwise_conv.bias","c4a2c24e41898d89d06df4da34065ddc2341a7d852739ccbb12e5bef17f3cfd2",384)),
        3576 => new(3576,384,15,L.Depthwise(t,"b.encoders.4.encoder.layers.1.conv_module2.depthwise_conv.weight",384,15,"36265b0181a4397845b34d6e2cfb862eea7ded492f959614515521012b9dd2cc","7228336346e8d6c0aa3dfbdbddeff699a55fdccd5a9e9a8afa64eeb5b2cfa95a"),L.Floats(t,"b.encoders.4.encoder.layers.1.conv_module2.depthwise_conv.bias","c3fae1ec31bfd391c1caa07b0553dcfa0cc42ab34b1d0a093dfc3a83131c4f98",384)),
        _ => throw new ArgumentOutOfRangeException(nameof(node))
    };
}

internal sealed partial class PeelConvReferenceStage0
{
    internal static PeelConvReferenceStage0 LoadStage4Layer1Pinned(PeelPinnedModelTensors t,int branch) => branch switch
    {
        0 => new(384,15,PeelConvAffine.LoadStage4Layer1Pinned(t,3492),PeelConvAffine.LoadStage4Layer1Pinned(t,3519),
            PeelDepthwise.LoadStage4Layer1Pinned(t,3508),3492,3519,3508,3521),
        1 => new(384,15,PeelConvAffine.LoadStage4Layer1Pinned(t,3560),PeelConvAffine.LoadStage4Layer1Pinned(t,3587),
            PeelDepthwise.LoadStage4Layer1Pinned(t,3576),3560,3587,3576,3589),
        _ => throw new ArgumentOutOfRangeException(nameof(branch))
    };
}

internal sealed partial class PeelStage0AttentionConvLayer
{
    internal static PeelStage0AttentionConvLayer LoadStage4Layer1Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank) =>
        new(12,PeelQueryKeyProjection.LoadStage4Layer1Pinned(t),PeelCompactPositionalProjection.LoadStage4Layer1Pinned(t,bank),
            PeelNonlinearAttention.LoadStage4Layer1Pinned(t),PeelStandardAttention.LoadStage4Layer1Pinned(t,0),PeelStandardAttention.LoadStage4Layer1Pinned(t,1),
            PeelConvReferenceStage0.LoadStage4Layer1Pinned(t,0),PeelConvReferenceStage0.LoadStage4Layer1Pinned(t,1));
}

internal sealed partial class PeelStage4Layer1
{
    internal static PeelStage4Layer1 LoadPinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,
        out PeelBlockFeedForwards ff,out PeelStage0AttentionConvLayer ac)
    {
        PeelStage4Layer1PinnedData.VerifyConstants(t);
        ff=PeelBlockFeedForwards.LoadStage4Layer1Pinned(t);
        ac=PeelStage0AttentionConvLayer.LoadStage4Layer1Pinned(t,bank);
        return new(ff,ac);
    }
}
