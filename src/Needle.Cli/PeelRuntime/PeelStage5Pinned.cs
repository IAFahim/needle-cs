using System;
using System.IO;

namespace Needle.Experimental.Peel;

internal static class PeelStage5TensorData
{
    internal readonly record struct Affine(int Input,int Output,sbyte[] Weight,float[] Scale,float[] Bias);
    internal static Affine LoadAffine(PeelPinnedModelTensors table,int node)
    {
        (int Input,int Output,string Base,string RawW,string NormalizedW,string Scale,string? BiasName,string? BiasSha) p=node switch
        {
            3907 => (256, 576, "onnx::MatMul_10358", "213ac74e62653c30307df696c4a565487ed45de7c331daa2038864576ca7e0b3", "f504c7ce7e2ce909fd669c4f667e5be09caa33a59f6ed8e6870d01d2f5cebf9a", "21ec82f227215613d4678a7686412dec8b5ec2bab934036437202b8a81a869d6", "b.encoders.5.encoder.layers.0.feed_forward1.in_proj.bias", "3ccb9d6ac4bbfc9c24dbf6fc0b22eb7227fc89f73e0adaf677079b239d66d06c"),
            3918 => (576, 256, "onnx::MatMul_10359", "0259e693c000faa36f3db8467387cbdf0b79afea5fbb40c6b07b431404a0f381", "e49234a8a47af371ffda2d5d6032f0db14171cbb0b7813a8623704544ae51818", "717c5184ea42f2d960ac9b4dfe7331bd17c7c1f9bbb376f1c3fdad79dd9c46d2", "b.encoders.5.encoder.layers.0.feed_forward1.out_proj.bias", "88c00bceb965bce0eca2089f6751d89dad0475f6ef52af8961492893e4388525"),
            3921 => (256, 576, "onnx::MatMul_10364", "82e7f0193e619b9abe10d33b5dc7fcaeae35a96cbb121c652a18e090848608b2", "10bf2bbcaf44ae2a8ed503372de55ad7594517bac69d8a3972d307dc625cf068", "cc03fc06c61ce53a4a3e5a54edb8622b0fa68b939b251ca67bc1f90076315833", "b.encoders.5.encoder.layers.0.nonlin_attention.in_proj.bias", "1f7648b8cd21ec56137d3e0a59437e802c6d4ca5a312036233ce88434eb09349"),
            3954 => (48, 16, "onnx::MatMul_10351", "b957c7ae4f62d346e366647d74c61356ebb6e06103302c87172e581709b5ae38", "88ebe2ac1c8459e77bb9b672d195249d2d362b13cb5dd024a1216bd9f1b4fad1", "8fd906c8a8d2b16d7cc8ec1ea21f42f8b6e6b403c0898705aa5577f211ee83d7", null, null),
            3955 => (256, 272, "onnx::MatMul_10332", "574b7b0965c90f39aa7b318a4d04231a22fa35c572eed0902db8a40c2c71330b", "aa411f5646cf414af623b138d2655bee6f9a782ec6bcaf446e217abba6123e99", "0ff94a858e3c354c6ecad35cee3c1ad0d9e549a5f2fbdf8aa74d180e962388b1", "b.encoders.5.encoder.layers.0.self_attn_weights.in_proj.bias", "6f29ffac7ec9444c74b18d623118dc02e87f22242280529773768365856106e0"),
            4021 => (192, 256, "onnx::MatMul_10368", "e14c0838d1a4fdda09d0f7a3b13f73c188792f49fa0929a3c0d102cac787309e", "cf4516ded02c2510e719b911f8fd150947422c32a00562d878e03d8388899b39", "fa2c4a1cb9869b09a8bf24fb9f080fc1e71a396214b6dd437a207f5aa36d410b", "b.encoders.5.encoder.layers.0.nonlin_attention.out_proj.bias", "59e5919e1dfaffc40665ba2d068e4aeaa9a65fde0c7be8a4e87ee868d5db50eb"),
            4024 => (256, 48, "onnx::MatMul_10369", "41d8327d5d16d48abfd46e32a034c694d696d64bf7ba072df208b29eec104c1d", "8683574ae761c2e53e46deb65147c0a34cc7d09afb91d5e8ae925e85d9ffaad2", "ec8d676346801504a52a940b06f2024d925334508b18bda55380858192df9dcf", "b.encoders.5.encoder.layers.0.self_attn1.in_proj.bias", "84dfeb70267459a6770cf626571c48e564407d918681c8827b206278255e4c84"),
            4045 => (48, 256, "onnx::MatMul_10371", "53a87026c11f581e3c337151dd2355289222692969049552eb6c4528a487dca9", "8f5192e3ab0ab275b7f15c606b8cf09c435089e21bda1fc06fa385b77abd0ac2", "e165bdc4abc0fafcd2f40598d802ae9a30afa494ffcaa1acbdf318abb0ebc880", "b.encoders.5.encoder.layers.0.self_attn1.out_proj.bias", "86dc87f435fbbc06ade61480f787559ef7552b38a3bc3b322a4c2a61dd5bf64e"),
            4048 => (256, 512, "onnx::MatMul_10372", "84298646cbe6c25ba8ddcc2c606ab2988d6835dd93f9654e79651e3a484dc42d", "e3385d44b10b8b2c25eee13370e27639a32bf1a1a632baf36d768d0a2ead8684", "0496efee68d7ec7764fe00f096acfb92e45f083e8cc634206d3831535e9e758b", "b.encoders.5.encoder.layers.0.conv_module1.in_proj.bias", "45e1597b4bb220c0f980c8b3745818eb08625782e9e2438d156a81906082fe0b"),
            4075 => (256, 256, "onnx::MatMul_10373", "3d3955555ebfa551cbc4bc7300e210865b2b196087bd895b7b4df33054ae96d3", "747171f6bf7a791d137c35478255fc34c9f854be057efce3e0d8eb93a78db07a", "08a09cd9a42c5ab8382844266fc8f9632cc58530f14715fda00eabf6a0693099", "b.encoders.5.encoder.layers.0.conv_module1.out_proj.bias", "745c08eca665c47813efdee243636677de540a89cb0a56ca753916c2a01e050c"),
            4078 => (256, 768, "onnx::MatMul_10374", "3abb7e4b724846b6dbb7dbec6730a25d376da08788118664ae87c93dae01340b", "c9764b015135f3040abf98423d6291f5c45f85e37e1a3f24a43b742ede1441f1", "773334e544323ca4ac51c0cccfc5d73e6a313110897793d14c257a1228f233eb", "b.encoders.5.encoder.layers.0.feed_forward2.in_proj.bias", "5cee59505274a3ad9fbc9bd24e36a5d9a4ad9999427b422aefb32963c6f68088"),
            4089 => (768, 256, "onnx::MatMul_10375", "c5e16ce2ed6483a95d80165335c2c6245c5970965c461e3d04db7b3a6bb30b89", "ccb5be37e5d0eaf3f5776b094d80e295593a46afbae332fb28e4b351279727e1", "7fbdee3d7b0f30e267c729df6a37fd944625a23902afe9ae285bd42ea3fba1ed", "b.encoders.5.encoder.layers.0.feed_forward2.out_proj.bias", "64b398ca6b3558888dbc804f1ae60dd06b600f52bddbff99b87f519bdb39abaa"),
            4095 => (256, 48, "onnx::MatMul_10376", "fed86fd51a4d7f96596806afd5f59f9c70aff930093aee1a94009887e843fdb7", "31445f33be6e132001e928e9f8e1b0b54c1a4f92c26bc70e93527b55b10ff082", "d4ed8d3ed4dd51abe4df0b5445a1e292b98db5b3876c739a79c78d38566e3a83", "b.encoders.5.encoder.layers.0.self_attn2.in_proj.bias", "ba51f92071ffabea6b275dc4f8c9d58711835fca16b5704573c4c1c15a55ce2f"),
            4113 => (48, 256, "onnx::MatMul_10378", "b67706f1da1e6450a4c4539c64bba4fdeb65522b872d971028dd7a1022985f3f", "0f333f957cc0bf24b0cd34a72ad3dee3c0fdfb5d54c85db1a8872a21ff1cf302", "fe224cce069d2d5392e85844fb636201f82ccfbe80598af92b799f41011ea5f3", "b.encoders.5.encoder.layers.0.self_attn2.out_proj.bias", "ff531362b478782544e2ece299169672cf852373605d2866fe04df6ae1e8001a"),
            4116 => (256, 512, "onnx::MatMul_10379", "ae50e80730a4186a3c7af27c4cb48d04f3a50e3c8e700eb214456c5c3ac7a03a", "c5256eccab76645016446dabcfe5d5dbd2ae3186a9487d7634cb5a385c3fb793", "c1b06d95cec547244f499e9aaebd975f5a7764a7617a799b926a664cfc5d3d1c", "b.encoders.5.encoder.layers.0.conv_module2.in_proj.bias", "ccad39b46023d5dd20d4e6ac4bddc9fda99e0b41e895baa86aa895c27b355167"),
            4143 => (256, 256, "onnx::MatMul_10380", "d8bce5623df707b2a5208d16d2d64a70c1f1e4fef4a8a53716178f535fa981a4", "550ec3b8be7bfff31d03a1ae500f58c0bd46ddc57486db33a49516da52a767ba", "b289baf742315f1ece46b76d9d226e5eba6aa36cf2183e4ede11af3aa6bd1e5e", "b.encoders.5.encoder.layers.0.conv_module2.out_proj.bias", "329fe97b6428e740294c9a8eb6371f8b248d66b7929a368ccf8fdc74374eab3c"),
            4146 => (256, 960, "onnx::MatMul_10381", "1c3b87e4c68babad51cf686e400d1eb23b96379206532f570a7b1e912ab8568f", "5f03a1da03e52db26d5980b2f814b331425e6b77575fb24d894cbbbc55111b28", "e658b9b6a80de78ab8aa9f166c702777d80fcdbc7d61d1ea32ecca234adbf46d", "b.encoders.5.encoder.layers.0.feed_forward3.in_proj.bias", "e1178cdc8ecad38ef7f039a1cd5357d7f0289e249d0ddf32d8f2c433809e3172"),
            4157 => (960, 256, "onnx::MatMul_10382", "a1840db7cb1b9d83c3711739d9c2cd13b53be93d03a6d1d3df9a88a5e0361d93", "c6b9e87924366410858b1d6f1b85e79c9ddda948a11bdf36bb6e00c742a3a571", "47af4df6d21d97e00e4e2c887318be707211b53af661a815257abc8937a1017c", "b.encoders.5.encoder.layers.0.feed_forward3.out_proj.bias", "ae096eaaa8c868cb0e04ea5ff47e9d634c46ecc20b60bdb0e636c0a38b3799ff"),
            4170 => (256, 576, "onnx::MatMul_10409", "02c1df2f712225bf6ff3d300e184df3f8523cbfb24421777ab75527535b8a755", "fc95f6fe2032a2d5528f6cef2ad0b4cbcaaa9e89accd173c94982fda6d310dd8", "70acc2d68cb1d414945d5bcedae3c47d4810c4ec6cab238b867950c40a394601", "b.encoders.5.encoder.layers.1.feed_forward1.in_proj.bias", "928fe954dc2d82cd8b7c0d713079cd1cba4dda5f06163c4d7bbbded40a6912ad"),
            4181 => (576, 256, "onnx::MatMul_10410", "aac33fea26e7bbcde17cc8b8d05f5fe9eb28864c20599badf010e38af70a1a85", "53b92ccacf827280b6f529327ae7f80af22a6d916addf6dd46dd5d067ac370e8", "bdca54e0594e1a1089d55a786ef7ed22f4e5c1cd822a3a9bace02bd563db9187", "b.encoders.5.encoder.layers.1.feed_forward1.out_proj.bias", "834a813e1be7476a6602659d607837442d5d7319045d36c67af24f1628f229ed"),
            4184 => (256, 576, "onnx::MatMul_10415", "21bcf79a29d287a248332f5fb8ff606f10e7548ef481319cfc74bbbca6f2f04e", "41bb461d1d1eb563b4c010acdae2bb39d2db39737dff3e342dfa00bc68684966", "fbcb4538c4f2366f14a37558ed4f119e47e075a662010705bed8e3ea944f2e08", "b.encoders.5.encoder.layers.1.nonlin_attention.in_proj.bias", "1fa79d34785c7915ab1e1ccbdac48fa8a085cbbb254354ae2c92ecd6be06166c"),
            4207 => (48, 16, "onnx::MatMul_10402", "a9328f0b657d85e4b49492b64e5415df4e209dcaf626418b35f62bc9b091e336", "4e3723f10742086baab3ffe9e771ad2c72b7e84e14ad337ae571cb36a942f4f7", "01d524f608d63d61c270aed533c3f7bb331ebe8177cfb32a2f9bcec6fd9e22a5", null, null),
            4208 => (256, 272, "onnx::MatMul_10383", "cdac66ffb73edee24adee7dd8f4384fa94412d83d7f17ad45246f3a629ca1ab2", "f8c33c506014bd8db4a812994b9e42052b06b5bc8709bbfcc96fba454e215381", "c30eda5397350d6c7b756faec185fa85fd849a20732916f6d8aaf73c19a94db3", "b.encoders.5.encoder.layers.1.self_attn_weights.in_proj.bias", "052d7d7be26d5d8bb92665cf83284066f9d10668a5fc2acd1f332c0ea8128f37"),
            4274 => (192, 256, "onnx::MatMul_10419", "57a43cb5fd43a29fbd723dc4c2956293c95183ec0e0027cb12ac005b1568ff0a", "17e012b3d597a8f44f6f2e1e8fb4ff41b27524a43a021675f54d7e1b20568037", "198c4ee2149b6b4c8bc84106588c9ef33fa861add1aa4f80133c7cf180482713", "b.encoders.5.encoder.layers.1.nonlin_attention.out_proj.bias", "9a665e58d265d89daa34178b219fa926d8121060ccba0a131fa7c9e78500f596"),
            4277 => (256, 48, "onnx::MatMul_10420", "4942c53ca9abdbd596da69f3e0d77c68eebf00c2c1793d1971c65be6019a0130", "de1a0149a8f72169dc189583858e87803b49acf6b380e46b84b77991731dae23", "d174832f9f312324bda43893b1389d075671486629b76725c125136f7c0625b3", "b.encoders.5.encoder.layers.1.self_attn1.in_proj.bias", "7076080d6e7740394269433f69bb6e420771f8f827612b83015bbcc4764122ea"),
            4298 => (48, 256, "onnx::MatMul_10422", "cbbdf077d1233819db84315026b66822dce1474b9c4cb4a0f6dc91fbd36f59b6", "746bdd9e9cd3bac20a58b38e2c2d128c9a00f508e525716439f429d9853bda75", "8bf4240b6ecd1451b9d179613ae4f6657fd6389dff2e0696f3390b4ef6564117", "b.encoders.5.encoder.layers.1.self_attn1.out_proj.bias", "cc60f67f525e6cd83e669efedcd73f5dcf6057ad75076e0e74264a8af306765d"),
            4301 => (256, 512, "onnx::MatMul_10423", "19d6d7664d0f200e5f2a45d6e6b437559aa59bf3b63baba9cbda9001cdf40b11", "879b852acd3960c832d0f4dc2cc212387d0b00732931025a830badd792346949", "7c301de24e65c33814e4a906d986863b28d4b7718a133c2b968f5342667eecb6", "b.encoders.5.encoder.layers.1.conv_module1.in_proj.bias", "d43463609f63d92fbdc1e57685c88358552be140dee4c0dd17bef7a13c1ce18a"),
            4328 => (256, 256, "onnx::MatMul_10424", "ad14eefcf2ee249e6c2e4cb9fd914de3c4dd9e2761b322efb463530e6140240a", "658bbc30fc8fc93d19972d2ce5253b3ceb60f9469c2425898469641c76fb2103", "4da50e8b0edf898a05a3568da6e220f43fd3346278a3b73c7e04d0fd6e41ba64", "b.encoders.5.encoder.layers.1.conv_module1.out_proj.bias", "7a1af5caa9a397b2745f132deaa9d23ab106aeee0aeeee4665b1e27e442d4cc2"),
            4331 => (256, 768, "onnx::MatMul_10425", "930e7b517e7a874b3dd985ef6e828e01a6252a7d889d055106b410513f0dcf43", "fd0ad29ea1ddfeb26a0a2605d062e5409e6439a1d61639660a8290651bb4f84d", "cc433f709a426fe68df056f75803ef5b4d4a5c6733d2859b57a818e87d43e322", "b.encoders.5.encoder.layers.1.feed_forward2.in_proj.bias", "8b6bf85fec2c5231788bd3de30af5b971eba4ddea98314a6fa54fc2b96db0eeb"),
            4342 => (768, 256, "onnx::MatMul_10426", "a0be6808b530f3e0a204879390fe16852d3233b47349fe808b3d62b82d196e53", "bb1298df779cf591b8efdea509748c58c097ddbb5116072e29b935c53cf46902", "3b80b1b36677dc1100c6c3fcf65469028c903bf02b04e9a326d098795f5fb0f3", "b.encoders.5.encoder.layers.1.feed_forward2.out_proj.bias", "d50580f8832568cbba2ec2711e28660a6aee84ba900061e9e3affa320dd1d88d"),
            4348 => (256, 48, "onnx::MatMul_10427", "1730e15750ce0464289bb15850a1f59d2aff57af60fddba399d5ad3069f17bff", "888368fe35ea817130757caa56f449ef62cbe6efd97a5237617c9173d613320b", "6a49660b4c6f2b0686f2ed7bf1fe438665d0728941acabe6fb53050f6da26ef7", "b.encoders.5.encoder.layers.1.self_attn2.in_proj.bias", "ff22c48e991bac9952bd604e258c463c88a0cb467ff0b59bb564c09d87ced45a"),
            4366 => (48, 256, "onnx::MatMul_10429", "c511fc2aadad9c5cec57d4b009119f7bbbe024e958ee60ffcaf2078bf44d2853", "9138fecbf1ba44be81be9f97091f67ba7fa812e26a47b58d2d1506724b7f2149", "8742850a1dc3366de90374b7cc71c0a9bafc5d0e3658ee875382a80be5907de2", "b.encoders.5.encoder.layers.1.self_attn2.out_proj.bias", "3e2b3ba0d0b7a6d1586b57c3952fc5fc087b108bd8978e09fa014adea520b41d"),
            4369 => (256, 512, "onnx::MatMul_10430", "2f58855d91f92f78c56767eb1f988bd792d44764c9ed43bd719c00ab8321da82", "c30c497d1fb995937e21e5c5c4312be0aba1ab3702a5e78b3a8e85c31a7822e3", "9e5c8fd2747715ee6498e3d988e4c4e653fd2efc088ed631db82af287c75503b", "b.encoders.5.encoder.layers.1.conv_module2.in_proj.bias", "afdfe9100380c2160f6b730409ba980bf8845f43086678bb584539e2c5b5657d"),
            4396 => (256, 256, "onnx::MatMul_10431", "6c4a11b52c6f741f7643d3331b34fa1186f6378d63a8698fd9bad686807b64f9", "02057afa85d7e9fa79baf52e838d0c1e7dc46a62021d490558d26251d6c56514", "5490b6cc39f4e1ca8770932ecab499731c53246c9617e13166898a5e48d9d5f3", "b.encoders.5.encoder.layers.1.conv_module2.out_proj.bias", "ede9fc5dbd23fd7ac45b118e41c005dc8519555098466e0f0e8572ad83d20c85"),
            4399 => (256, 960, "onnx::MatMul_10432", "0d55c314bd8c35f227f036d2af3d3d460834c854ddf59338933ae96762ab42b5", "62b393cc68132d51a2e56f5580492792e0df53396e7ce13859d42eece480d19c", "1a6ec8d85fbb4bf601f8a6f0cd96325a4fbd9ae8b80a43edaaf8a1206d7b7337", "b.encoders.5.encoder.layers.1.feed_forward3.in_proj.bias", "47d55d89c9149e86997b4b9ca8f6d8125d5c1771ab68bff9b88a743e3da14d83"),
            4410 => (960, 256, "onnx::MatMul_10433", "6dde27255fc6258fd3ebaac5db7a0f738b19d9ebb59edc1a5eae71f0a66cd768", "0d67d6d3b5982fe34b282833e1446a26f137ee1603f542b83bbd791725373093", "f5beb2bdc8b2902fa3bc1ba6aed825d87af8b1c1611fb735ce974a0b74699509", "b.encoders.5.encoder.layers.1.feed_forward3.out_proj.bias", "d34cc2f97470c4e498e004dcafa1e3b11d8342e99091a07f577cc1785e2eec46"),
            _=>throw new ArgumentOutOfRangeException(nameof(node),"Unknown direct original stage5 affine node.")
        };
        var weight=PeelDirectTensorLayouts.Matrix(table,p.Base+"_quantized",p.Base+"_zero_point",p.Input,p.Output,p.RawW,p.NormalizedW);
        var scale=PeelDirectTensorLayouts.Floats(table,p.Base+"_scale",p.Scale,p.Output);
        float[] bias=p.BiasName is null?Array.Empty<float>():PeelDirectTensorLayouts.Floats(table,p.BiasName!,p.BiasSha!,p.Output);
        return new(p.Input,p.Output,weight,scale,bias);
    }
    internal static float[] Midpoint(PeelPinnedModelTensors table,int node)=>node switch
    {
        4092=>PeelDirectTensorLayouts.Floats(table,"b.encoders.5.encoder.layers.0.bypass_mid.bypass_scale","43583071120fb565f8caed7fef4bc8b9900be7b6803b495777e8a6f929f8b4d6",256),
        4345=>PeelDirectTensorLayouts.Floats(table,"b.encoders.5.encoder.layers.1.bypass_mid.bypass_scale","848baceedb61cbdff8bfc50e6b837a13c2016e1834e555bdd4ecb50a9a3cbc26",256),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    internal static (float[] Bias,float Scale,float[] Bypass) Terminal(PeelPinnedModelTensors table,int node)=>node switch
    {
        4160=>(PeelDirectTensorLayouts.Floats(table,"b.encoders.5.encoder.layers.0.norm.bias","f3737dc78a3242892f34263f39ac3de9ee8d6bd9101f14175aaf861bf9fc18a0",256),PeelDirectTensorLayouts.Floats(table,"/b/5/encoder/0/norm/Exp_output_0","f126963c42cb72234dc83e26c79538e09c7b6c8a1be3885954a85f2f2af9d93c")[0],PeelDirectTensorLayouts.Floats(table,"b.encoders.5.encoder.layers.0.bypass.bypass_scale","e360ce6805d826c0192b2dc0202a9d7c87c7593805f2dbb9b7b44a1f183aeac7",256)),
        4413=>(PeelDirectTensorLayouts.Floats(table,"b.encoders.5.encoder.layers.1.norm.bias","1cd06a7db7d2688adbfa3bb98b56bac1a6ff5db0750c0e254c25009ebd9bb64e",256),PeelDirectTensorLayouts.Floats(table,"/b/5/encoder/1/norm/Exp_output_0","c21a181c97ba79a06e41f3f57ee3502570ff181a8e6140c9e5565c003b2b889b")[0],PeelDirectTensorLayouts.Floats(table,"b.encoders.5.encoder.layers.1.bypass.bypass_scale","a2330c1788a8350490483d2557d1e18b198b360a48cb54a040f8e87170b41eaa",256)),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    internal static (float[] Weight,float[] Bias) Depth(PeelPinnedModelTensors table,int node)=>node switch
    {
        4064=>(PeelDirectTensorLayouts.Depthwise(table,"b.encoders.5.encoder.layers.0.conv_module1.depthwise_conv.weight",256,31,"8ea15ef2ef04a4b4da809466f872029af5d29c96e9f16d34cb38b6509ae9d44c","b8090530eaaf099a7f5f13d6da178a7bf7bb9004e1db1fd8126f945af392dc70"),PeelDirectTensorLayouts.Floats(table,"b.encoders.5.encoder.layers.0.conv_module1.depthwise_conv.bias","260ea9bec52713f11b5420a84bf0e72792326ffc780172c0a3fa5ad3b5a41c8b",256)),
        4132=>(PeelDirectTensorLayouts.Depthwise(table,"b.encoders.5.encoder.layers.0.conv_module2.depthwise_conv.weight",256,31,"67676c0c0f8c204383ede7918bbfa81abd0df75dc6a10969d09c1bff75e7b013","3275cbb0bf00fe8b1e9db34e57232ac70593b9d4cc584f761eee748fcd795852"),PeelDirectTensorLayouts.Floats(table,"b.encoders.5.encoder.layers.0.conv_module2.depthwise_conv.bias","4cfbd32e608f755e12312099a16e05b996672156da7098ddb85ef4f234d5db9f",256)),
        4317=>(PeelDirectTensorLayouts.Depthwise(table,"b.encoders.5.encoder.layers.1.conv_module1.depthwise_conv.weight",256,31,"a3a21fb36cfe338b52685d8659d78715f3a6e7e13a1a5a811f170596452a396e","b687fc8c663578e82b8e7b62f9f5c126279804eba3cd2df2b060a2d8647d3747"),PeelDirectTensorLayouts.Floats(table,"b.encoders.5.encoder.layers.1.conv_module1.depthwise_conv.bias","7a0193f377c78e367cdc2cee467e9f95676556cd06df9de758a187317ac36b22",256)),
        4385=>(PeelDirectTensorLayouts.Depthwise(table,"b.encoders.5.encoder.layers.1.conv_module2.depthwise_conv.weight",256,31,"82e129bdd38714a4935cf4b9a59b063fec7ab18a8da15577b373300f693790fa","1e065a4f36918f626eed883aede16e0fb31828c1c0cd37d8d731b3017c3be928"),PeelDirectTensorLayouts.Floats(table,"b.encoders.5.encoder.layers.1.conv_module2.depthwise_conv.bias","70bd5d0e779c5725db1a6bb1531e809faab4d23a5ffd3d57039fd0ed25b656d2",256)),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
}
internal sealed partial class PeelFeedForward
{
    internal static PeelFeedForward LoadStage5Pinned(PeelPinnedModelTensors table,int node)
    {
        int hidden=node switch {3907 or 4170=>576,4078 or 4331=>768,4146 or 4399=>960,_=>throw new ArgumentOutOfRangeException(nameof(node))};
        var a=PeelStage5TensorData.LoadAffine(table,node);var b=PeelStage5TensorData.LoadAffine(table,node+11);
        if(a.Input!=256||a.Output!=hidden||b.Input!=hidden||b.Output!=256)
            throw new InvalidDataException("Unexpected direct stage5 FF shapes.");
        return new PeelFeedForward(256,hidden,a.Weight,a.Scale,a.Bias,b.Weight,b.Scale,b.Bias);
    }
}
internal sealed partial class PeelMidpointBypass
{
    internal static PeelMidpointBypass LoadStage5Pinned(PeelPinnedModelTensors table,int node)
        =>new(node,256,PeelStage5TensorData.Midpoint(table,node));
}
internal sealed partial class PeelBlockTerminalNorm
{
    internal static PeelBlockTerminalNorm LoadStage5Pinned(PeelPinnedModelTensors table,int node)
    {var p=PeelStage5TensorData.Terminal(table,node);return new(node,256,p.Bias,p.Scale,p.Bypass);}
}
internal sealed partial class PeelBlockFeedForwards
{
    internal static PeelBlockFeedForwards LoadStage5Pinned(PeelPinnedModelTensors table,int start)
    {
        (int n1,int n2,int n3,int mid,int term) p=start switch {3906=>(3907,4078,4146,4092,4160),4169=>(4170,4331,4399,4345,4413),_=>throw new ArgumentOutOfRangeException(nameof(start))};
        return new(start,PeelFeedForward.LoadStage5Pinned(table,p.n1),PeelFeedForward.LoadStage5Pinned(table,p.n2),PeelFeedForward.LoadStage5Pinned(table,p.n3),PeelMidpointBypass.LoadStage5Pinned(table,p.mid),PeelBlockTerminalNorm.LoadStage5Pinned(table,p.term));
    }
}
internal sealed partial class PeelQueryKeyProjection
{
    internal static PeelQueryKeyProjection LoadStage5Pinned(PeelPinnedModelTensors table,int layer)
    {
        int node=layer switch {14=>3955,15=>4208,_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var p=PeelStage5TensorData.LoadAffine(table,node);
        if(p.Input!=256||p.Output!=272)throw new InvalidDataException("Unexpected direct stage5 QKP shape.");
        return new(256,4,p.Weight,p.Scale,p.Bias);
    }
}
internal sealed partial class PeelCompactPositionalProjection
{
    internal static PeelCompactPositionalProjection LoadStage5Pinned(PeelPinnedModelTensors table,PeelCompactPositionBank bank,int layer)
    {
        ArgumentNullException.ThrowIfNull(bank);
        int node=layer switch {14=>3954,15=>4207,_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var p=PeelStage5TensorData.LoadAffine(table,node);
        if(p.Input!=48||p.Output!=16||p.Bias.Length!=0)throw new InvalidDataException("Unexpected direct stage5 positional shape.");
        return new(bank,p.Weight,p.Scale);
    }
}
internal sealed partial class PeelNonlinearAttention
{
    internal static PeelNonlinearAttention LoadStage5Pinned(PeelPinnedModelTensors table,int layer)
    {
        (int i,int o) p=layer switch {14=>(3921,4021),15=>(4184,4274),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage5TensorData.LoadAffine(table,p.i);var b=PeelStage5TensorData.LoadAffine(table,p.o);
        if(a.Input!=256||a.Output!=576||b.Input!=192||b.Output!=256)throw new InvalidDataException("Unexpected direct stage5 nonlinear shape.");
        return new(256,a.Weight,a.Scale,a.Bias,b.Weight,b.Scale,b.Bias);
    }
}
internal sealed partial class PeelStandardAttention
{
    internal static PeelStandardAttention LoadStage5Pinned(PeelPinnedModelTensors table,int layer,int branch)
    {
        (int i,int o) p=(layer,branch) switch {(14,0)=>(4024,4045),(14,1)=>(4095,4113),(15,0)=>(4277,4298),(15,1)=>(4348,4366),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage5TensorData.LoadAffine(table,p.i);var b=PeelStage5TensorData.LoadAffine(table,p.o);
        if(a.Input!=256||a.Output!=48||b.Input!=48||b.Output!=256)throw new InvalidDataException("Unexpected direct stage5 attention shape.");
        return new(256,a.Weight,a.Scale,a.Bias,b.Weight,b.Scale,b.Bias);
    }
}
internal sealed partial class PeelConvAffine
{
    internal static PeelConvAffine LoadStage5Pinned(PeelPinnedModelTensors table,int node)
    {
        int output=node switch {4048 or 4116 or 4301 or 4369=>512,4075 or 4143 or 4328 or 4396=>256,_=>throw new ArgumentOutOfRangeException(nameof(node))};
        var a=PeelStage5TensorData.LoadAffine(table,node);
        if(a.Input!=256||a.Output!=output)throw new InvalidDataException("Unexpected direct stage5 conv affine shape.");
        return new(node,256,output,a.Weight,a.Scale,a.Bias);
    }
}
internal sealed partial class PeelDepthwise
{
    internal static PeelDepthwise LoadStage5Pinned(PeelPinnedModelTensors table,int node)
    {var p=PeelStage5TensorData.Depth(table,node);return new(node,256,31,p.Weight,p.Bias);}
}
internal sealed partial class PeelConvReferenceStage0
{
    internal static PeelConvReferenceStage0 LoadStage5Pinned(PeelPinnedModelTensors table,int layer,int branch)
    {
        (int i,int o,int d,int r) p=(layer,branch) switch {(14,0)=>(4048,4075,4064,4077),(14,1)=>(4116,4143,4132,4145),(15,0)=>(4301,4328,4317,4330),(15,1)=>(4369,4396,4385,4398),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        return new(256,31,PeelConvAffine.LoadStage5Pinned(table,p.i),PeelConvAffine.LoadStage5Pinned(table,p.o),PeelDepthwise.LoadStage5Pinned(table,p.d),p.i,p.o,p.d,p.r);
    }
}
internal sealed partial class PeelStage0AttentionConvLayer
{
    internal static PeelStage0AttentionConvLayer LoadStage5Pinned(PeelPinnedModelTensors table,PeelCompactPositionBank bank,int layer)
    {
        if(layer!=14&&layer!=15)throw new ArgumentOutOfRangeException(nameof(layer));
        return new(layer,PeelQueryKeyProjection.LoadStage5Pinned(table,layer),PeelCompactPositionalProjection.LoadStage5Pinned(table,bank,layer),PeelNonlinearAttention.LoadStage5Pinned(table,layer),
            PeelStandardAttention.LoadStage5Pinned(table,layer,0),PeelStandardAttention.LoadStage5Pinned(table,layer,1),PeelConvReferenceStage0.LoadStage5Pinned(table,layer,0),PeelConvReferenceStage0.LoadStage5Pinned(table,layer,1));
    }
}
internal sealed partial class PeelFinalEncoderAssembly
{
    internal static PeelFinalEncoderAssembly LoadStage5Pinned(PeelPinnedModelTensors table)
    {
        var combine=PeelDirectTensorLayouts.Floats(table,"b.encoders.5.out_combiner.bypass_scale","764075aad8ac24b0846ac8b4f4f394a78f9ea1d58b4bc37febc1d6d7b161e431",256);
        var down=PeelDirectTensorLayouts.Floats(table,"onnx::Mul_10449","f4c1fec577eaf68e3c1f3e8abb656ea7134abe9d8a1177f1055e7fb44fce9a36",2,1,1);
        var weight=PeelDirectTensorLayouts.Matrix(table,"onnx::MatMul_10450_quantized","onnx::MatMul_10450_zero_point",512,512,"06bb853197c16ba1d6b0fb35e9d556916df802d5f2cb70b57c40878fd30b9ccc","fe21c931fd0243b630987c7f598ef30f9d83ffc6d9329f6d765624c57ef10541");
        var scales=PeelDirectTensorLayouts.Floats(table,"onnx::MatMul_10450_scale","0a5a1a2f718e6fc78a433114fb885bff29c442b76eee328824347817af1e4e9a",512);
        var bias=PeelDirectTensorLayouts.Floats(table,"c.bias","4ceefa1e0fd0bc8b468081e97b2f58cdf1176b748d4a65fadad73d1dcaafd1db",512);
        return new(combine,down,weight,scales,bias);
    }
}
