using System;

namespace Needle.Experimental.Peel;

internal static partial class PeelStage3TailPinnedData
{
    private static Affine Load9(PeelPinnedModelTensors t,int node)=>node switch
    {
        2552=>Read(t,512,1152,
            "onnx::MatMul_10075_quantized","a4d04d38f22ddb4116511276b4b3d2646093c1380065fdf80140acdc090a3069","680f2b0166d081b68cdd64807caddd205b5237b99b739760228813a41a7591ed",
            "onnx::MatMul_10075_zero_point","4cf9816ed1062189ff0c8d427fba5e912cc68fc9af76cf7f08fd255977de3b33",
            "onnx::MatMul_10075_scale","698519cc71dfce77c2eda04f99300824c86768e5493c56303f87d8a9c22600e3",
            "b.encoders.3.encoder.layers.2.feed_forward1.in_proj.bias","1fb650ecb45dc931437d02f0d29054f3f7907134dec419d044b56238a78c14d3","621449ab0503c353725edd8d12e45687d64584cd7bdb11f365f1ed7bcd2869e0"),
        2563=>Read(t,1152,512,
            "onnx::MatMul_10076_quantized","10777f658b576451c9587fd4b0b75a87ecc28046db00419ea49bc83aa2ceedd5","2b438bcefa780dcce7ec65af8d149adb547ecf12ea082ded34e4fd12e9537faa",
            "onnx::MatMul_10076_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10076_scale","46b57629aaf5fc52e15bcf23a7722f6e0994f5160560e77b6ea93584d6cb2692",
            "b.encoders.3.encoder.layers.2.feed_forward1.out_proj.bias","f530b17b83d9522f4ed58954f74b1cd1bc76aea796ca9445b8ec03e2f907563d","6980f6e7b5eb3d5a48aaca9be8a38ec452eb70c86fc21a724690bafa68dff233"),
        2566=>Read(t,512,1152,
            "onnx::MatMul_10081_quantized","a48a77048a54d3b5a0efade48c76e5bdf146eb42900de41bb3ee9fd04328522e","0b537a796b0301373811d10c0fb7addf3514714d652b81812f1944fe9e0cc2ae",
            "onnx::MatMul_10081_zero_point","4cf9816ed1062189ff0c8d427fba5e912cc68fc9af76cf7f08fd255977de3b33",
            "onnx::MatMul_10081_scale","a4485e0065676e8d13f06a9ad63522b254bd32bcd66adfee30bc62956328dcc2",
            "b.encoders.3.encoder.layers.2.nonlin_attention.in_proj.bias","37a102ecb11b65ed70d884c7cfda150e0f5eadb8fb4973c1997b7955c1d43c8e","9ac7f8e724b16b2aba9d95aae85cdaa8e222273dda2c692f849984db429ed894"),
        2589=>Read(t,48,32,
            "onnx::MatMul_10068_quantized","2d52c7ffea1e3747ce18de43f337ebf7304117bfd615d2ddc1ad6948d10b6964","9ba9375b0c594450b798cc10a0ab0b59bdadd8c58dc6ab7c4f86eb5bea50b804",
            "onnx::MatMul_10068_zero_point","66687aadf862bd776c8fc18b8e9f8e20089714856ee233b3902a591d0d5f2925",
            "onnx::MatMul_10068_scale","ab44554ac6f6b5734ec8cea0412b847830586ca1721bed71bf99e10d05f405d3",
            null,null,"749ab16f7fa9c223e7c5a36026b8f7cbd6883a77b636d2ad23db1bf706b344e5"),
        2590=>Read(t,512,544,
            "onnx::MatMul_10049_quantized","e8ed056f7a7360789d789d690c14e9f6fff0e520b5b1c97276c8cb5b75673506","2fa1a897e58863567b1f12720aa8a7f1a50501e8c84ac16cbc9b700ca0024d68",
            "onnx::MatMul_10049_zero_point","44ddd2f478477ebd1c1cd5b99400af48cd46033c59173195f48870e608cec810",
            "onnx::MatMul_10049_scale","1c6be4c4f978f34ccd24806579fbd7f3137d404f6b41c4505b5c64f42f599556",
            "b.encoders.3.encoder.layers.2.self_attn_weights.in_proj.bias","309f89098d40b1233413afa98eefd529c300a28a84e13336f92d0c8eb8500422","09838971e83b7868040d6b45d02a9c5a718df119925907e55e5d6a9e5096a297"),
        2656=>Read(t,384,512,
            "onnx::MatMul_10085_quantized","f49e42335d78b4062d139f294bdab6f903ee8f26c2201872bda5fe8c2167f4b6","114b6df9cf33fef9ff855c7214f424f176beb46604922b34cf0be09d359475e9",
            "onnx::MatMul_10085_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10085_scale","3d51279f19c12764153bdef25640b9cc9572b7fb911aa5abb5c9188911325e11",
            "b.encoders.3.encoder.layers.2.nonlin_attention.out_proj.bias","7672bc8b86d0652964faa609c14c0b83137481a625b2a723709f9412301ce8a3","4efe6790c43ddb9e544bc3501931e4497f714391dcb92487721501dd152018a6"),
        2659=>Read(t,512,96,
            "onnx::MatMul_10086_quantized","73463109026e83eb8e8a8e2ce3f63b4f6f64999875fd956978e5541997295f03","598563224bf2fa22ac356b2bf8e316d93fde827c187f0792128fb86fb424a7f9",
            "onnx::MatMul_10086_zero_point","2ea9ab9198d1638007400cd2c3bef1cc745b864b76011a0e1bc52180ac6452d4",
            "onnx::MatMul_10086_scale","206a7326e20708e2b6fc87ff40e33422ce2eb113d8ff6efea45c5a267195cf3b",
            "b.encoders.3.encoder.layers.2.self_attn1.in_proj.bias","6078042da48529238f898daf7c35b8be1ed1ff7d00e7404a3ed55da69bcbe4a0","ca5f978bd4b5896838bd0d025be235bade07eb279de139ab86ea1ae760abcfba"),
        2680=>Read(t,96,512,
            "onnx::MatMul_10088_quantized","ba13a0200be9d6536f7ac4776c2dd389be31f5028dd2cf9fddfe4a1c25c27ae9","b70df9a2a3bd05d0c7ad592129df4f6d3a43209a4fb7aa9d9542fc03285aa6e4",
            "onnx::MatMul_10088_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10088_scale","18f289763fecf9225c1584fea75f557126376230d8af4a80ef699e625c717050",
            "b.encoders.3.encoder.layers.2.self_attn1.out_proj.bias","a4ae81ad11eb9bd266f9cab3d0c3b7ea4ed70d0762fa08b5af5122f830b14592","7521e73f7a982856133b7be2b5af1c7cd6785e8386f7388001973396fd42e674"),
        2683=>Read(t,512,1024,
            "onnx::MatMul_10089_quantized","7da9206b929fda8f530712412c472030cbeef12a6efcfc51190334c6f43e1574","3272c0bfeb97b202a815bf9b46ae3030e54516153ce7ac2ae3c626fc15805a65",
            "onnx::MatMul_10089_zero_point","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef",
            "onnx::MatMul_10089_scale","2f2790902a787985acd84b54513e3a49db8915ffdaa853b2412fa93b0d8a79dd",
            "b.encoders.3.encoder.layers.2.conv_module1.in_proj.bias","493afbdc523a7cc21a7de8af73eb96b65f35e8f9fae42e67f9fe0598122b9564","7d8e903831e46bb9b9ebf5a18871f4cc33ce790ebae927b22e3b083e24b1a122"),
        2710=>Read(t,512,512,
            "onnx::MatMul_10090_quantized","351c5850eb00d1b124d9f4053b25cb8e610a129b4cc95ef6f78095ab17e94da5","a09cfc414674e9b450d2b0ddc90b625098525a2e0e4dc3b8c4161a86d5d722c2",
            "onnx::MatMul_10090_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10090_scale","4b820c6b6126cbd3320b5d69bcd599dfb833c1155a07caeaf55b6cfa3ab7a748",
            "b.encoders.3.encoder.layers.2.conv_module1.out_proj.bias","a360bf8167702ca92b7c924c969dec30a812c6eb9790133abe73ab29d71c6ea1","101c0d4499cd854f4e3bc5c32459f2e427da80c6025e0b487c03b4fabf22316e"),
        2713=>Read(t,512,1536,
            "onnx::MatMul_10091_quantized","13250b8c9da6142d17db9655d3ad9a0bb5fd6c80dcf4e99c386efea334060ebe","1e19aaff406dcc1a27a0ee20065978df8f977df631d0816739ad20584573fb03",
            "onnx::MatMul_10091_zero_point","80422bc3d307b4a25bdafcc84ac7fb01cb55a09810e8b0f37bb12e0edb5c48ca",
            "onnx::MatMul_10091_scale","7f61621cd0cfdc64a69728f2559b89ee4b4d2a52e05f62cbc95aed97640d6672",
            "b.encoders.3.encoder.layers.2.feed_forward2.in_proj.bias","0d53f92eb10d7c2cd9099158ccf55ed8b81c110f3fa7851e19644b745d9e163d","f5afe9e8393e3eb74a6b2d0464537c8a050f8287392e37b16644b478db0ffba4"),
        2724=>Read(t,1536,512,
            "onnx::MatMul_10092_quantized","ad04890a971cc576cd9c879016fc0bed138f6cad26748c6e2f951f6650441667","880f402571e21c68d6911368996324d6b0dc853f98cebbe96f8f1609f3ef454e",
            "onnx::MatMul_10092_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10092_scale","c537fb7411c6960410d08171f51938287ef7b6e4b97983fb61492d345a521b26",
            "b.encoders.3.encoder.layers.2.feed_forward2.out_proj.bias","1ab5214e4285fad56a41dea037ca9b0a1eb7bf7e09d18d327586478d57b90a67","8ae96fe12e48ae5c7acaad176f59759fa93f670557f47443b1911650026fdd72"),
        2730=>Read(t,512,96,
            "onnx::MatMul_10093_quantized","d03a81fe87275680ed99acb0aad5f97ae3c5b697ab467ce2cde483f38c99a27f","96908e4c9fd50dd51ffb5d6031b54f3276f7109443976dbd1760e485a4a25e5c",
            "onnx::MatMul_10093_zero_point","2ea9ab9198d1638007400cd2c3bef1cc745b864b76011a0e1bc52180ac6452d4",
            "onnx::MatMul_10093_scale","879aafcec1cc731d50a9d74bb895c311d436089638cc7c3df02d54d85b1eb866",
            "b.encoders.3.encoder.layers.2.self_attn2.in_proj.bias","f9aece4435e588b27d5f295316d817dd25427912b5a89b91dadbaa2bab9460a6","99cc1215ec1f8c6322221c1424d7514e24c5e8d74e36f33c24a892131e3e1578"),
        2748=>Read(t,96,512,
            "onnx::MatMul_10095_quantized","96e9afccbda097acdc73ae9af9a0489f9dc661d7b0bb7863f61ea431c4414524","15be974cf19bf96e9e00f92592e066d9d943010214f01dab5f2bb6d9278a2537",
            "onnx::MatMul_10095_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10095_scale","1250b5559dbbfa158088ccc7c2a56520c2b93ba410811cb88bcd869c6c1291ad",
            "b.encoders.3.encoder.layers.2.self_attn2.out_proj.bias","e1261b8b447205a5fe4b4751d7c7bf8074bb78d1cb3a26b9142ef34bf232ace7","8704f594c77e2047db9928722b258c5bfebe3d57073103ef8a4c22956e5c32c2"),
        2751=>Read(t,512,1024,
            "onnx::MatMul_10096_quantized","e34404df705f0a1234fece26efd07eb928ada8874560010d8b6d999a4a9c9147","f67730c606efa217e3188801b7b43d80395d64c105c461f2ba6a77ffad585dce",
            "onnx::MatMul_10096_zero_point","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef",
            "onnx::MatMul_10096_scale","0c916641052ce41b80886b213c761d0ffb7f4f91e40cc99a88a6dd99688c49db",
            "b.encoders.3.encoder.layers.2.conv_module2.in_proj.bias","b33e19a9b71e33f83d8ee6b6b1a3954ce64c15c4a353e8525d89f1adc5bc35a4","482ed8e3bc2080fb4897e03e57f346ff5c029a8389c9a358419f08a39617e341"),
        2778=>Read(t,512,512,
            "onnx::MatMul_10097_quantized","ce0a802e173308994c384bdeadfc738f475fd9222015d6bc970f4b347410a58b","e812298f42ea82eda38870170faa230cc336245c12f345c0e30fe205eda5a3aa",
            "onnx::MatMul_10097_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10097_scale","1d7dae7469c0ff5e1242d50091e62e52dc3c84d7b5673c625aa56591c20f7822",
            "b.encoders.3.encoder.layers.2.conv_module2.out_proj.bias","07cb9c52472554c82f9e67da5e246b37e7dac3e984622775c04e09f6e7b20e0c","b428aefbbfc515ba76ef24f95a90ea61a2c51920fa316f4ecf866c912ad7b1b9"),
        2781=>Read(t,512,1920,
            "onnx::MatMul_10098_quantized","a5da682975acf9d19e1ecc198ee4a6a137673e95cdfbf1552029950236a2e9cc","9ff2a01409bddb1cb2e7d30644a0c5c63befa2d24b73f10aace67d1771aa5638",
            "onnx::MatMul_10098_zero_point","155e437b946ac82ae591ff382b8d19efda9397b2282672dbabd91ec31ce8a651",
            "onnx::MatMul_10098_scale","126149b004fdacfd352e0d9267a67376b148ff2306ac9bbaa3e6d53b609d66c1",
            "b.encoders.3.encoder.layers.2.feed_forward3.in_proj.bias","dfb92ad4b84ea2f436b797ff9a5c4f4197bba746544fda8f2136fdece89953aa","67cb52171fb99e472ef363744554d711a2cb058491609b3dde4db6f81a9ea51b"),
        2792=>Read(t,1920,512,
            "onnx::MatMul_10099_quantized","d892238fe8a53781f37b9ecea0eb4f13ad194338f961ef5cefef66853d9deaac","588dcb4b84b280290c24fabe51d932bc49f7c95df6835885abdbb7f500edfbfb",
            "onnx::MatMul_10099_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10099_scale","c56651f48840f6433bac8480c80725a9de1ea0264efb055e191e1faeaf751259",
            "b.encoders.3.encoder.layers.2.feed_forward3.out_proj.bias","a452e560f0b16786b4cdaf65c1c5f2562a3033bd528e4cdd5e6e2b216ecb2a44","dc732888a746be8b1c05df782d4a0ced8a97a98732ecb96b1369331ddc39cb02"),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    private static float[] Mid9(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.2.bypass_mid.bypass_scale","1f32c5620cf18144341b10880340ce321729a0314ae43cd0fa673b17606ab3bc",512);
    private static float[] NormBias9(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.2.norm.bias","dac9a10724cfe0af558ca4d3797a18f395cd55fbfb25010f551eabd38534401a",512);
    private static float NormScale9(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"/b/3/encoder/2/norm/Exp_output_0","ad16645c2102b4827394422303b4ad8180378ba3aa9192db3ab0087aa79054b2")[0];
    private static float[] TerminalBypass9(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.2.bypass.bypass_scale","cb0bdd24331281e857bd289db536b98460c6e557acc582c5f75f7edec266f60f",512);
    private static float[] DepthW9(PeelPinnedModelTensors t,int node)=>node switch
    {
        2699=>PeelDirectTensorLayouts.Depthwise(t,"b.encoders.3.encoder.layers.2.conv_module1.depthwise_conv.weight",512,15,"579f00d1bdd8b2d9946926d2240e65c60994ee846b0fbbfb0b691f96c7b693fd","db27e8ed3da8f16c693ac439c5df3640e09b9555711798b06e54bd6de4acef30"),
        2767=>PeelDirectTensorLayouts.Depthwise(t,"b.encoders.3.encoder.layers.2.conv_module2.depthwise_conv.weight",512,15,"12f17a33992bc932c35b8120a4a76c7bc20b66e34538a10ebf2574fa6b3e38b3","292c9c457a8158a39542da785f6792d85b757efaaa68d8df9bd568d96444290a"),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    private static float[] DepthB9(PeelPinnedModelTensors t,int node)=>node switch
    {
        2699=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.2.conv_module1.depthwise_conv.bias","90edd5f99d65454a8e75e52ae02553cbb3de1ff8348de1dc5fcdef742d07e647",512),
        2767=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.2.conv_module2.depthwise_conv.bias","e1dc0457e115a89d5239f808df66721c7b41a7dc3d114fc3a08a9137b9ad8c42",512),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
}
