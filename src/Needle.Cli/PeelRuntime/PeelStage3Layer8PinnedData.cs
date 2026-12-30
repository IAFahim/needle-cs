using System;

namespace Needle.Experimental.Peel;

internal static partial class PeelStage3TailPinnedData
{
    private static Affine Load8(PeelPinnedModelTensors t,int node)=>node switch
    {
        2299=>Read(t,512,1152,
            "onnx::MatMul_10024_quantized","5d7260865caa746bfd75cfc0bdd8e839b3359bde27a908798ef7ef2f24189e31","cd7001047303d64e2f7478575e50af8e9ec4e754540af17f396fcdee6823312e",
            "onnx::MatMul_10024_zero_point","4cf9816ed1062189ff0c8d427fba5e912cc68fc9af76cf7f08fd255977de3b33",
            "onnx::MatMul_10024_scale","a83f4e30644e6d6435ed6402dba9104a004261d2764f57f84d49973334ed37ea",
            "b.encoders.3.encoder.layers.1.feed_forward1.in_proj.bias","96121b20e1b19d6bd71b8f82bd64c7dc85bcb084a8f268946dceb006a39c6e5e","2b2db77b6abcc864075eb302b88b292c48c6ce9871008a20aa74303f748ce6a9"),
        2310=>Read(t,1152,512,
            "onnx::MatMul_10025_quantized","eee03f78940a8c6262580eef543f928556572d9d48e054debbcd06d7c6a45a64","db09a7ae7b70e201c8ac93053234762117efc0e05c9fead25856a24f1c78d123",
            "onnx::MatMul_10025_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10025_scale","fa68eb807c9f2a861d9bf03509d442c42bedd8bffa1b6ef359150ea5ea167dc2",
            "b.encoders.3.encoder.layers.1.feed_forward1.out_proj.bias","9002cc0221ea1daea32a5d3e7f92b0114d4b6f5b5800432da0021a1c008f7776","922dd12135ede4f028a9cddbfdbf8538f898459b941791304ef62394dcaeb3a7"),
        2313=>Read(t,512,1152,
            "onnx::MatMul_10030_quantized","195fe5c4a07fae9a4f1968b656403b2ed1c355ef609b85c0bd17178b9f42773e","a1456c9d5c072245c7f46f6f1f641d9d1222de5373d5adaac9c6640ea577a7c3",
            "onnx::MatMul_10030_zero_point","4cf9816ed1062189ff0c8d427fba5e912cc68fc9af76cf7f08fd255977de3b33",
            "onnx::MatMul_10030_scale","7f8636be7cc955647555c09d2be0389073081968d509406c4a8706372ad4840b",
            "b.encoders.3.encoder.layers.1.nonlin_attention.in_proj.bias","d470b47cf553aaf98e6d7c5da3df2078953d00c2f27606b9c3bf9f3df416cc0c","029346aba1f7d4e9b7045a7791ae0468c1ce21673423ce8c5d18eb12cb491bb0"),
        2336=>Read(t,48,32,
            "onnx::MatMul_10017_quantized","0e1039b4fe8634403e23126be70aa33396ba42405aa5ee412caaa96366329611","4f3dd689c4faab9f15e0d39acc4436780118b7ee4752d8e51eec9a454cb11ff9",
            "onnx::MatMul_10017_zero_point","66687aadf862bd776c8fc18b8e9f8e20089714856ee233b3902a591d0d5f2925",
            "onnx::MatMul_10017_scale","a54c67a5c535a6e37b94e7c0c75a83f2c384471a22a9d15dc0724670cbb89895",
            null,null,"a825667a9d0d45122e1fa25c5c8ee4312d679fdf016bea31f658debb4f833f61"),
        2337=>Read(t,512,544,
            "onnx::MatMul_9998_quantized","938dad156ff2e55d1dd395a1c17ad0bf55376c9f093e9deec84da5bf3d56f33d","d3419ba5e5b1511362a9bf673df928de0cad747a27b6cc1b3cdb58dd7cab9666",
            "onnx::MatMul_9998_zero_point","44ddd2f478477ebd1c1cd5b99400af48cd46033c59173195f48870e608cec810",
            "onnx::MatMul_9998_scale","c4ca6e0204bca26f77a046ed0ba5c69a4adcfb5698694e039249f0a0643f2d54",
            "b.encoders.3.encoder.layers.1.self_attn_weights.in_proj.bias","b3947d182bc008932e87d581979c18822c38333d93ff0fe4c45d7639cf24f4dd","579f7d0d383aa03916c426a09fed39411ac39855ac54a992ac32ce159be2a802"),
        2403=>Read(t,384,512,
            "onnx::MatMul_10034_quantized","eb3080758ac57e436636e92e6de851c994e3df5ae8cf87e888e0b5798aebb170","e200fb5f74c66bb817baf5d025f69998428695dfd4df2671d753ff84e19373ce",
            "onnx::MatMul_10034_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10034_scale","a956e0b0230d3e53056f9c366f4b5fc357f4b798d5bc85718cdf0f1112b0aa18",
            "b.encoders.3.encoder.layers.1.nonlin_attention.out_proj.bias","975ea743b5ecde294186487aab24d06b34c00d9019135f258f994f4325720a8e","d60038f74f4c62cc81e3bbfe7a429be96fbcaac2111d37bfff417a9506594f7f"),
        2406=>Read(t,512,96,
            "onnx::MatMul_10035_quantized","a4e31ec584ad37d4f64453353f9cfdce86aae4f7631421cc8054a337d87378bf","640e1bcb47bf57b3d951e7c9b90f38d792fdc6b4ec558a66ce176358bf71713b",
            "onnx::MatMul_10035_zero_point","2ea9ab9198d1638007400cd2c3bef1cc745b864b76011a0e1bc52180ac6452d4",
            "onnx::MatMul_10035_scale","a7e7b6a7d173cf1a8076ed1317a4aa79328d4858f4d8056a5dd7adecd04b5cfe",
            "b.encoders.3.encoder.layers.1.self_attn1.in_proj.bias","64a0bb966a6a36ad60fb6a46c94f320101d4f4ef3cf4dd0fc99ed50fd942ee72","539ed5c344a7a829c4cd03745850ea5b54f899ff3be28aa89919ce440e238f31"),
        2427=>Read(t,96,512,
            "onnx::MatMul_10037_quantized","57ba79cf450ff456ab05ac6bcf5e7520a69c5c6052ccee93c5ce1936692878eb","9091e4606686d0f10d579660128d750398e0e042a564335b180d66f6f00681ba",
            "onnx::MatMul_10037_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10037_scale","4c5be40e63b8948c95fce6e271393e1dedfd24633961f70f9d7122c6c321a9b3",
            "b.encoders.3.encoder.layers.1.self_attn1.out_proj.bias","762c9e5025ac321075000d22861cd46adee139f77143858ec4d93f79fba1edc1","b6779b571e6d8e1ae65adbdba9f1ff43e5d05521af83061e0e4da65058a270f6"),
        2430=>Read(t,512,1024,
            "onnx::MatMul_10038_quantized","a5ac3e4bf1e4699b435952475bc93c3d8a0dea52d8fffc02aac135c4db9873b8","a1dabe92ba8c5a6956493ead79fc17cd7524419cfca9e067584eec1457220fae",
            "onnx::MatMul_10038_zero_point","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef",
            "onnx::MatMul_10038_scale","61ff9d1dc6eb1b99ce5d2409dcdaed62419a44cd16e37bcb071ec23ca857688b",
            "b.encoders.3.encoder.layers.1.conv_module1.in_proj.bias","bb0741dc913c809d87b26b59b3d75f5ea950537d7700c76e82e990209d0f963b","1e52d0410ed4aaa07f6087527f56620d34b28e9a866b666803ad3c26577e7cd2"),
        2457=>Read(t,512,512,
            "onnx::MatMul_10039_quantized","88b09748b2964282464cdd914d3ca57e42517f4af260de51219a9a88c313f6aa","961f53b3dfc33c27aa388b9d05bfa68479e62f1553a71c3de28e494d26692a29",
            "onnx::MatMul_10039_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10039_scale","ebf5b4cea3a8c7a8fc64a54c90915ea9d9998c647dd3ef17558a3f16bdc4fb1f",
            "b.encoders.3.encoder.layers.1.conv_module1.out_proj.bias","b16229c6860b1d3be4ddafca6a257ad997d0cbe9e5658b03b2bb471a51528aed","2febd5ee46d164c2c02942407d49d302b3676b466c6195eb0d3263fff7371cef"),
        2460=>Read(t,512,1536,
            "onnx::MatMul_10040_quantized","a4a3cf6cc9fde31eeb3186f6257093b9cdf6bc96c20f4ffd4262513c4e70db27","55204056bdc4d3541fac4cbcb8385cb94c91eedfb021e65f48c3654882ac6edb",
            "onnx::MatMul_10040_zero_point","80422bc3d307b4a25bdafcc84ac7fb01cb55a09810e8b0f37bb12e0edb5c48ca",
            "onnx::MatMul_10040_scale","3bc8ed81e3663c374e3a382b4f63df471abdb169b6645696950a62a216c4f4dd",
            "b.encoders.3.encoder.layers.1.feed_forward2.in_proj.bias","008ed35af37de2cb5a8abf8049dcf7669ab35306fba583d891efb231a821950e","e5c6d8a7944edab59fda113028b5e89ba977e2cfc77a1d8e63fdaa0c0d8898ef"),
        2471=>Read(t,1536,512,
            "onnx::MatMul_10041_quantized","f213368872a775f0488aaa59daf8742cc447480f658109115d5c5e5b2a071055","7308e70b77d4450135b816c19069c45647d285709f17058f293d3c662a676a0e",
            "onnx::MatMul_10041_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10041_scale","59c4595542e3c5e49f9c785aa6602464c38c4a3086cef685f2aadef73f608dea",
            "b.encoders.3.encoder.layers.1.feed_forward2.out_proj.bias","13b8c68e87b47adbed3036c6e1745707096bbccd65754c748d9f523629d27bf3","5a330384cb45304cac9b821a19e171df5275be447f8956c022edccc1393bffd1"),
        2477=>Read(t,512,96,
            "onnx::MatMul_10042_quantized","03ee90b35f75b3fd24ed0db2d5fc14031bf7b4fdcfdaa04b0476e8a0aaa607af","b1dc1095bc5ea58e6c957fe1b679da472e8f8152df239276eb8c6b9c534af9af",
            "onnx::MatMul_10042_zero_point","2ea9ab9198d1638007400cd2c3bef1cc745b864b76011a0e1bc52180ac6452d4",
            "onnx::MatMul_10042_scale","840275079b17c727617616508bfa99015c3090f6571b507e089cbc241a44aa01",
            "b.encoders.3.encoder.layers.1.self_attn2.in_proj.bias","857a814099bf67b4bfe4d55a0a109c2db16d756b4c4ea272a96229443e056ef2","939980ff554038eb12d8e08356f89308f2ce747628ff5e78cf2dbf0d28feddc8"),
        2495=>Read(t,96,512,
            "onnx::MatMul_10044_quantized","f849d6a1afd0f57e900cac740d994e056a12fa266d267e5932979f154acdc4d7","2186f11db86410d85928cd1364ddad8c72c260d583a40dbda646a2ebfd6d6d6c",
            "onnx::MatMul_10044_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10044_scale","22cc3b732828ac0d5c42febd113568a61397f7836ed6b2cbcbf1ab8d4d2ee9c7",
            "b.encoders.3.encoder.layers.1.self_attn2.out_proj.bias","c16351ed194634abc5dfaad6afd14ff969ead1d4776926e293c613cd7d0100dd","b4fbcb614f5854f2c4dd68e828e030a809376275031e9963efd622c55a1f423e"),
        2498=>Read(t,512,1024,
            "onnx::MatMul_10045_quantized","55d79708db55046e5f85ba018d7934e62aff04d9650d92eeb246d7d4e0d60239","1b503418149f66e4afd5e3c651ff9f91b0073adc8c40aa7a81579920149915e7",
            "onnx::MatMul_10045_zero_point","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef",
            "onnx::MatMul_10045_scale","108b43bd817837c207c9580958c28f1ead3eef267def4c84ddbda2549ba91a8c",
            "b.encoders.3.encoder.layers.1.conv_module2.in_proj.bias","e51892d91882382831395806394fd624d57df93af48b5094ffbac0a659ee02e8","326edaca21d356a19ea6ccc5c4c0fc26c9243a9a79ad47dc02fdf5a61666b3a1"),
        2525=>Read(t,512,512,
            "onnx::MatMul_10046_quantized","26913d0806e0b81b25e6ff55217f1b5ff499e2366c4addca8a95485be1487972","0796ec1eaecc67f54dbfd0eab5e6035e13a715d537d3e7f3c30e664ed4481d88",
            "onnx::MatMul_10046_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10046_scale","2b7d0f2a76b3a12e8bf86d1aed3b523e8c8d38342a95b90dbe63de387b877a3c",
            "b.encoders.3.encoder.layers.1.conv_module2.out_proj.bias","a0bae4dc2fb716bd9af9d2d454122e7be9d3e6dffe7ef31809323632c6c9a2c2","4e542d9562f15fcd8049c9614a776c6dd4bb16efd8db009fe802ae8fac31d977"),
        2528=>Read(t,512,1920,
            "onnx::MatMul_10047_quantized","be3e04ef76398a94ca83035713fd8d8844aa1ca5a3cb60e4120e9ecbcae50316","ca95ec5a5c0f4826f7ea6bef22e6bce7411ed88b01e315d1b155a553d778c6d8",
            "onnx::MatMul_10047_zero_point","155e437b946ac82ae591ff382b8d19efda9397b2282672dbabd91ec31ce8a651",
            "onnx::MatMul_10047_scale","3f030013e0f92c477c2a3e1abcd69c6bd92aac904c103226b0e83733d63a6736",
            "b.encoders.3.encoder.layers.1.feed_forward3.in_proj.bias","c368b183fa4a7cc9244f65e49e8b7e8a90aa871a512ac384e4b41e1014ac01da","81e66e8bf172c64d0fde3890144c5e8a08a5d76cb43e8404105d763fa209ce95"),
        2539=>Read(t,1920,512,
            "onnx::MatMul_10048_quantized","7c66a8fea47b96b1de55f13c16a9aa0c33a0c2769960d5d08e6b65c00513fadf","502a354b026de1ab2551ac1da2dcc1bd2ba66ea4624bfc15103b23f628e7bf5b",
            "onnx::MatMul_10048_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10048_scale","65969d5946025c85aee053fad23ceb216eb9fd4c900e4ed5ed85bad6ee613a5b",
            "b.encoders.3.encoder.layers.1.feed_forward3.out_proj.bias","b6ffc0a1340fddd118d7921b5ddd39166adcc372d4e3085236bdbb4e8a5d6faa","106cc040317fddebd554f37f92d45944219ad680239445bca941cbba83218b62"),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    private static float[] Mid8(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.1.bypass_mid.bypass_scale","3a78150c064d46eb37ec2f12cc47224e4b6d8de34733b307cd66f723716070c8",512);
    private static float[] NormBias8(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.1.norm.bias","d4a459daee5f89056c1e3c25b6db31eee02fdabe27c1ccffaae96761c142832f",512);
    private static float NormScale8(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"/b/3/encoder/1/norm/Exp_output_0","170fe5060c8686d28720f848313528e54cb2c4a02f4435df273a1a43e09da000")[0];
    private static float[] TerminalBypass8(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.1.bypass.bypass_scale","3b7584da056c7d565625fad6318c30bb499d3ce18973d6d0fae93c5d9c8fa354",512);
    private static float[] DepthW8(PeelPinnedModelTensors t,int node)=>node switch
    {
        2446=>PeelDirectTensorLayouts.Depthwise(t,"b.encoders.3.encoder.layers.1.conv_module1.depthwise_conv.weight",512,15,"19ea1ce3b0b05fa641930b6d0313ce78dad479a9d6f99e2930cd4b387f3fafb0","591b66e04d4f59b356e617a6f80d2ef4345d742c32962cd01f1d7c6da931d232"),
        2514=>PeelDirectTensorLayouts.Depthwise(t,"b.encoders.3.encoder.layers.1.conv_module2.depthwise_conv.weight",512,15,"7a46dabdb8b2270cc210e42ddf0f9e1b63ddf7ec37d6fc7287d3d8d9b1ae7bda","a3f461ac38543cbd939be242b7539d77771d73ccebc36288400da93b2fbe20a2"),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    private static float[] DepthB8(PeelPinnedModelTensors t,int node)=>node switch
    {
        2446=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.1.conv_module1.depthwise_conv.bias","3228c4f2d5f35205afaa65009153410a9fa475352afb764d2c1dad72a3e18028",512),
        2514=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.1.conv_module2.depthwise_conv.bias","242718f10cf184c917eb75fb91df248c8c7978bfb911267fb2f2476439b7ff2f",512),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
}
