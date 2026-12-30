using System;
using System.IO;
namespace Needle.Experimental.Peel;

internal static class PeelStage2TensorData
{
    private readonly record struct Pin(string Name,string Sha);
    private readonly record struct AffineSpec(int In,int Out,Pin W,string Normalized,Pin S,Pin Z,Pin? B);
    internal readonly record struct Affine(int In,int Out,sbyte[] W,float[] S,float[] B);
    private static AffineSpec Identity(int node)=>node switch
    {
        1211 => new(384,768,new Pin("onnx::MatMul_9806_quantized","749c19a2387fd2b7a0d740ad1fba9774e1b9f820c845e76793a845d37b0f786a"),"6457898ab004055878c79cec731b199d472c7f3332b765d8d858d40cb15a2af3",new Pin("onnx::MatMul_9806_scale","c74212759de38b8867bab6a2fc958aa741ee6d358009f8c5ea7ccfa00eeede0b"),new Pin("onnx::MatMul_9806_zero_point","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),new Pin("b.encoders.2.encoder.layers.0.feed_forward1.in_proj.bias","1541b9161daff6fb0b254f544687d21521c7643391a7ebe1fc7e728341c83d35")),
        1222 => new(768,384,new Pin("onnx::MatMul_9807_quantized","7a9572a7a992b25d0d2920a0a3966388fa231c178480478d2082490a6cc64816"),"f537b4977f869c64a123546104101a3ed87e681e90cba0749e752e570c0449e2",new Pin("onnx::MatMul_9807_scale","87b3202b601df26d5693ed13291b290a949f20aedbdb01bb317d4a4c4766a59a"),new Pin("onnx::MatMul_9807_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.0.feed_forward1.out_proj.bias","97f1fd3d691baf2308b8727c9a049f3db096df2c6fb18f074e7cab152832433a")),
        1225 => new(384,864,new Pin("onnx::MatMul_9812_quantized","52e40dd7a8afff902239bed747fc77b331ca617bcdaa22aa9c141927b892e928"),"f1c69adf7b49028bb15d9f3955065d7d696b84efcebf1615647dcffca76e428e",new Pin("onnx::MatMul_9812_scale","712a6cb0c1a2950f94d603f9cf2832ea5a602e832eeaabc78ceed50869c58f42"),new Pin("onnx::MatMul_9812_zero_point","0ed9e26c3f1435e498beb2369bdf5a04a7fe4f0e302068ef2c308e1ff872b5f7"),new Pin("b.encoders.2.encoder.layers.0.nonlin_attention.in_proj.bias","5a55acf3369a2a6889265e618c01037ae08ac93ec401aef2ee6e8c02f42ee895")),
        1258 => new(48,16,new Pin("onnx::MatMul_9799_quantized","04a13e660ca0dfa9f3ac5d1dbcbd52f0e1f5455ba9347ac94a2b0731b516234b"),"080d9926ba5783e64e5d91fcd24f81cd5757d86c97edc8e4e2a68cc3dd3e072c",new Pin("onnx::MatMul_9799_scale","a6645396b41527b0afa2728880e5eba02ec551e018331ffd1b9fa2ffbd021aec"),new Pin("onnx::MatMul_9799_zero_point","374708fff7719dd5979ec875d56cd2286f6d3cf7ec317a3b25632aab28ec37bb"),null),
        1259 => new(384,272,new Pin("onnx::MatMul_9780_quantized","1820bbb3e23f95eb812a59716373abe912e66dd3c051c177944bbda8b7a600d6"),"63e72cf2c93f8c7939fabcf658dd69386ca2a677038b6c79fb59be9576ca1f0a",new Pin("onnx::MatMul_9780_scale","97e931050e03aef224cf2caae6e47a3f98c59082a8880a6a5abec3199dd26381"),new Pin("onnx::MatMul_9780_zero_point","e4d879a3407de578f579dfab4366fcea75a6649c683d9efe4f056f6505437574"),new Pin("b.encoders.2.encoder.layers.0.self_attn_weights.in_proj.bias","7cf7cbb9a7dd36c15d5ab1f9b831ddb57226a392d618949ed4a1402fb8978c7c")),
        1328 => new(288,384,new Pin("onnx::MatMul_9816_quantized","6846bcf3fad7bf82601e9849a3d8298946cd17ec78ed01fcf11d3a572818da6c"),"f36442f6ec89fa1cf8396a6fc3217f24bd72eddb4d289297436d6c88461c5488",new Pin("onnx::MatMul_9816_scale","ac8d73f66626c227ff6359e6cc4a92e63c0e0a9dfae2b8499daaadccb49c3735"),new Pin("onnx::MatMul_9816_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.0.nonlin_attention.out_proj.bias","6685ec1daeec72330ec6e6b87a0eb6c093bd23598e71abdb9ce1f68eaaca5794")),
        1331 => new(384,48,new Pin("onnx::MatMul_9817_quantized","c682d9d4685bcfbabf0c15ab24975049309071d0a66a17b37ad5216e12a0f6b0"),"f5e10f46e220d8b4dfc8bee94b91518d1c4e4530f55554a9ce3092f218c72840",new Pin("onnx::MatMul_9817_scale","478b183ab1773c25e0b8cf1346c37fb1728314eff850116ab3232bff87189c55"),new Pin("onnx::MatMul_9817_zero_point","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),new Pin("b.encoders.2.encoder.layers.0.self_attn1.in_proj.bias","ad488f9951631afe88984d15ea08d356a69a3b8a74957b2d27087392e35d957b")),
        1352 => new(48,384,new Pin("onnx::MatMul_9819_quantized","7c63ce700740143f8da0f9612914c5286f925498ebed0a87c22f06c817387bad"),"d11b266984501b9e3dbdc19583d942b67029f9f72a352d902c816a64fdd018c2",new Pin("onnx::MatMul_9819_scale","d3bf40226a4cfdc97e55071ed3d4abbe524a5f88ce56cd141fb38377ca1f0edf"),new Pin("onnx::MatMul_9819_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.0.self_attn1.out_proj.bias","9d08e1746e9c3604db68537e44083079f95737d9d7f12d9a4007cda536862e29")),
        1355 => new(384,768,new Pin("onnx::MatMul_9820_quantized","80dd4ef02a7e2a16d365532a7506d3d343a353c6a385b90b4f6d8381e06d54a8"),"5be0ca27ca80f2f80999a6142a9abba8cf5bdc2e5667906b29a460283ab6aa00",new Pin("onnx::MatMul_9820_scale","72e302b648df501f7451e0217b2351be5548b7061c557108737162a0000fcb0d"),new Pin("onnx::MatMul_9820_zero_point","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),new Pin("b.encoders.2.encoder.layers.0.conv_module1.in_proj.bias","cb40225abe74369af0c70a45c317572eb8c127b3ef7ca67e52c8f55aaa4bb534")),
        1382 => new(384,384,new Pin("onnx::MatMul_9821_quantized","06f67356aee76cffcf954fa8a245ad24a76dc8d28b05d8cb81d8f8ce86fc2f32"),"0e21e24e4a10db488668dd2986f2078c2bdd1eb8a2c994b634193edd46f4c3db",new Pin("onnx::MatMul_9821_scale","4138a20659de784b3902068041aa5e79c1bad053ad8e0d228076f6ce21c573e5"),new Pin("onnx::MatMul_9821_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.0.conv_module1.out_proj.bias","3c7b8cb301addbf817a16ac1f751d2ecd81f45c1a9ab6d0b7e0c585195a72b33")),
        1385 => new(384,1024,new Pin("onnx::MatMul_9822_quantized","7c03ade1ccc06d8be1a4319ae4b089d598325221db303687cae40d98fe751f09"),"6352117a65ee8c9dfeacad1ed81e7738db7703b9ce1251f7d4f495c05949e580",new Pin("onnx::MatMul_9822_scale","0c52c007a1fa1fe5185021165f4c81975a0a3513131a8b04db3edf6f98b766cd"),new Pin("onnx::MatMul_9822_zero_point","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef"),new Pin("b.encoders.2.encoder.layers.0.feed_forward2.in_proj.bias","3a7346232c376424067591c1590e93aec9da0eb199dc745b7d8f9a8a42a7be1e")),
        1396 => new(1024,384,new Pin("onnx::MatMul_9823_quantized","3418df874e832ed209c10a55fd5c95ffd38b5178c7858e83614ffe009327c7e0"),"ec3cd6799b1ee10c73213783e8580fdc5e30c2e723f18161804c335f17e39e07",new Pin("onnx::MatMul_9823_scale","1318d1a67fd1de4cb4f124e077fedcf3dfbd02cb713b206e59b65ca2d3c52c78"),new Pin("onnx::MatMul_9823_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.0.feed_forward2.out_proj.bias","cc7894845f24d96f2085fc9cd84eb47b0c876a67050cd5fbbf3c09d4afa7d51f")),
        1402 => new(384,48,new Pin("onnx::MatMul_9824_quantized","eaa42ab7024ac688be695f8c6fb94173c66fcd545ed98e999a882c88937d254c"),"97c919d57f598521fa27e37c2773e33e9db060febbf7719fea356729536b6cfa",new Pin("onnx::MatMul_9824_scale","8f520bd9d084560a03a21adeade8599b58b54f77f67047fecc1613723c81f7a2"),new Pin("onnx::MatMul_9824_zero_point","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),new Pin("b.encoders.2.encoder.layers.0.self_attn2.in_proj.bias","966cf34162f0edf6c0df9b0221765f88b5cc0c5838dd486211ddd64a844bf74f")),
        1420 => new(48,384,new Pin("onnx::MatMul_9826_quantized","287c356665735f48c57a6fe547215ba90cfc52a42a9f22cc359872515117d83b"),"85fcd7eebff9cebceb884e4ae274b1fa39b698c7b2bdb69c75003687b7d2b940",new Pin("onnx::MatMul_9826_scale","90f3f08bd54fe08ade8e24b6831e2d474087d59dba6f96c56a74c30728f97fba"),new Pin("onnx::MatMul_9826_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.0.self_attn2.out_proj.bias","71a01627fbf9e77239638f393addccb58bff3be8e43050fa58b921734efe4fd4")),
        1423 => new(384,768,new Pin("onnx::MatMul_9827_quantized","a56c912b848e11429e8e541e815832fa1e58c5f32a49a6b0b9b1c2af304ef081"),"43fb113d885a266946af9a211e5d952c2a9f83707c1be0478e3a15188d71ed1e",new Pin("onnx::MatMul_9827_scale","62171ef039e251c5ce49648342dffef5b1dcc14444158710fcd402d0e3771655"),new Pin("onnx::MatMul_9827_zero_point","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),new Pin("b.encoders.2.encoder.layers.0.conv_module2.in_proj.bias","b02af01fd05e76121c73c763cb05701f0b6140593f7ea20923150a5ed6ce9c83")),
        1450 => new(384,384,new Pin("onnx::MatMul_9828_quantized","776ea3736c6ee4756ff254bd4f56d2c9321f43625763e874ab74cb6261327fa8"),"17efb091dc881cd7ba04bb1c0bf202fb251d791773f9bc0cbc192ccd4efc4582",new Pin("onnx::MatMul_9828_scale","9fc472780141bac43a772a52a9e05d8e56ca02d347cb1cca30f7e03cee0f4285"),new Pin("onnx::MatMul_9828_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.0.conv_module2.out_proj.bias","b8cd710f863b759b9116a42caa9ebb9b9dea14fe2d57f935bb5d259510d97efa")),
        1453 => new(384,1280,new Pin("onnx::MatMul_9829_quantized","51f611d682cd844459e5d3f8322d096104d4b3fa6d1d3d6abd5a5bdb6104b45e"),"ee86ffd4274a149f440a60588579ab71a1157b5e11879f312de803857932255c",new Pin("onnx::MatMul_9829_scale","51c7e9e5b55fcd41cadd14d6515c8e4ce03b22578f0556a402226bcaa43fb67f"),new Pin("onnx::MatMul_9829_zero_point","bfe492baf731a0dbf6e1e050f5bc3fe8c1b049383194dcdf82f023bfa409f462"),new Pin("b.encoders.2.encoder.layers.0.feed_forward3.in_proj.bias","2614f110884fdea7b66c618e0b65c52660d7f69dda545969496f71d451b87715")),
        1464 => new(1280,384,new Pin("onnx::MatMul_9830_quantized","2c781f817a6d3636e2ea2963a19031f9866f5fef2112ef1064701be11ecbbc6a"),"1cc234b98ca0c51f8935927ee694043d461b6dd6ee2b6b97d192218bbd9a28ad",new Pin("onnx::MatMul_9830_scale","fe40528e8c54e74ca05eb7d4d1e1fe500cae4a25b4ab0e7e00eda7a29c881712"),new Pin("onnx::MatMul_9830_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.0.feed_forward3.out_proj.bias","518e19049e2ff51902e597864e3e8ef66fdb4f73ab2590454d7ca271a1bf1d3d")),
        1477 => new(384,768,new Pin("onnx::MatMul_9857_quantized","43eacfcb9b27802fb15ef085e194e2881fbd442e2034a9b0d7e31266ecaf98b3"),"78be4508892dfdf9d2aaeb0bbabc50ea735cfc99dcd40eca283b24521eaf9d72",new Pin("onnx::MatMul_9857_scale","7f293ef25176a65df5cd92f7056a48629c00e622a837137c68e89a82b506aa63"),new Pin("onnx::MatMul_9857_zero_point","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),new Pin("b.encoders.2.encoder.layers.1.feed_forward1.in_proj.bias","931495c5fdd81be79bb472d8c4e4e842377f5e9c0b296151eb40a0848c6c2316")),
        1488 => new(768,384,new Pin("onnx::MatMul_9858_quantized","7ad6b9b08f9573c6ac373033576c228b93d669780aad8dd55ad75d9a0646ab5b"),"71a415bde1f5f3cf4b5030c923dfcc8746ac2c36d3ffbfbb3948208e0654b96d",new Pin("onnx::MatMul_9858_scale","823e731a9ad85f50a8b03e9f86a067a5c85a44e77743921253ada0ad68217179"),new Pin("onnx::MatMul_9858_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.1.feed_forward1.out_proj.bias","2d9bd20d98c60d23596b153c08f8e9e2756b9de60864a35ab0ed3fd6d8e52de5")),
        1491 => new(384,864,new Pin("onnx::MatMul_9863_quantized","4bdf2f5e05ebe3a52fbc9d238113f77894a576da3305b3aa0b090e9fde359b02"),"7e67732715dcefb81780bce2ff38722e90b8819d6056d4a98fe420e15bd7f047",new Pin("onnx::MatMul_9863_scale","5c22234c5f53fa7b39f7b9b539775ee977e000292705b26246ae3ec5904441f0"),new Pin("onnx::MatMul_9863_zero_point","0ed9e26c3f1435e498beb2369bdf5a04a7fe4f0e302068ef2c308e1ff872b5f7"),new Pin("b.encoders.2.encoder.layers.1.nonlin_attention.in_proj.bias","31b4c505bb2a41fccc7654416a20863cdc75728e4a6cc3e4c3c3ed827e6940f8")),
        1514 => new(48,16,new Pin("onnx::MatMul_9850_quantized","25ea661cdcd2b692a0c27e321be446675231dc53e004c8d264b53595b1e1bd9c"),"28144efa6339153415e7b2b4134d6439a363b305c1907f4ffd0490505f8f4677",new Pin("onnx::MatMul_9850_scale","c0dfcb5a5d95e260a1f721649a7204e22804dbceea387c00caca3c1d97c2b094"),new Pin("onnx::MatMul_9850_zero_point","374708fff7719dd5979ec875d56cd2286f6d3cf7ec317a3b25632aab28ec37bb"),null),
        1515 => new(384,272,new Pin("onnx::MatMul_9831_quantized","241d84c606bded02d36faaee8f69d0308f4b15638453060ab0d8af828fd39c37"),"b2d2daf20ee931977021431c74f2e12ebae094ab04fdea8fd1c40eaead083541",new Pin("onnx::MatMul_9831_scale","1588a2b0fbc1fe40767397f55f4424cc3c7b87793d3182b33162dbe5cd44f876"),new Pin("onnx::MatMul_9831_zero_point","e4d879a3407de578f579dfab4366fcea75a6649c683d9efe4f056f6505437574"),new Pin("b.encoders.2.encoder.layers.1.self_attn_weights.in_proj.bias","a80fbc46daf6c5b74554d7c6670479962ab241b570a5633c57f2cc9416dfa137")),
        1581 => new(288,384,new Pin("onnx::MatMul_9867_quantized","6ac57e91f4ae9b9018c9b8b2589c5bb803e980e555e0b358183219c409d6b800"),"add3dd8cd658b33b4d3d50fd31cda63b0b81a75e35fcd12d8b0537aca65e69d9",new Pin("onnx::MatMul_9867_scale","b2e83e4c23a711bcb79b8d55b3069a00183d33ce317b8213d71e24cf024cd945"),new Pin("onnx::MatMul_9867_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.1.nonlin_attention.out_proj.bias","a9d54797082210e44e9f25b7c774f45b0efeca049355df1b8d1117fbfbb77840")),
        1584 => new(384,48,new Pin("onnx::MatMul_9868_quantized","ce10671c65bb276f71ddcf35e4428ffe8b3715980ce10dcba67bef032f89bcd7"),"7dbdc0965a02ab3e0fe6b821fcef1d66843972b9965b956ee2c04ea3ad2bc1e8",new Pin("onnx::MatMul_9868_scale","0005dc3231ff5658f846c5503230951f853246187e7900b3d7a067f0563fe1f1"),new Pin("onnx::MatMul_9868_zero_point","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),new Pin("b.encoders.2.encoder.layers.1.self_attn1.in_proj.bias","0cde37e105f6d8ece4a8fdeba84c2926ab2574b2f9e95fd2d4ba6183cf6dc544")),
        1605 => new(48,384,new Pin("onnx::MatMul_9870_quantized","bb79663ad15924201d822b0cf7b0151b1bc6b664c3f5ffb4a94c17f7bf0345b4"),"be6aaa694cf67842f73ba9c33240a583202c85e3da2d4b74dc7d7ec64dd0451b",new Pin("onnx::MatMul_9870_scale","2a4cc939e1091e5378909ef5316031c5c2ea9f08cf616e2dc710d8094f19d662"),new Pin("onnx::MatMul_9870_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.1.self_attn1.out_proj.bias","452273c3cc995391be36c4f67e3c28d1113fab7c22d33e8f44d7fd830c6ae714")),
        1608 => new(384,768,new Pin("onnx::MatMul_9871_quantized","39a2a50f8dd299cbd448d212820e1e3b1096a73565faf98949e8ad8aaff9fa87"),"c813e6e7bf023041c64c36b29e1a09f176dc7ad54a4ba0a60264a97ba1e19114",new Pin("onnx::MatMul_9871_scale","ba75b9fa495cc300b5cbeda2f9e9895abfd43f21aef3e3a39db3b5913f37ba11"),new Pin("onnx::MatMul_9871_zero_point","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),new Pin("b.encoders.2.encoder.layers.1.conv_module1.in_proj.bias","f83b2d9d2e25af79f70ed2d1d3019084a8b66ed580fca1e49124c49c67e57cf1")),
        1635 => new(384,384,new Pin("onnx::MatMul_9872_quantized","70da206efbe7187db80a8cdfcbb19bc8219a9b3671374bad835a203159d8d120"),"a3b339cd155ba2e6cc30a5e31afb255ea1cba8eada8cc027a100b3ed1b4d86e9",new Pin("onnx::MatMul_9872_scale","af9c170d1535fe7be135093df4991f1b86b6047ab2be2711f68792951d404db8"),new Pin("onnx::MatMul_9872_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.1.conv_module1.out_proj.bias","f886eae780162607d0b93eeca0f287b961e9c108d79efb5746bb7d5db02c575e")),
        1638 => new(384,1024,new Pin("onnx::MatMul_9873_quantized","aced83e1931eb5d9b3e4743e6551520ce36c7c28d00524c3256343ed53e68877"),"965850900c2fcbc5f77fba969c9a3bca71ae00aeb17b2796cb39b8cfb99d6f53",new Pin("onnx::MatMul_9873_scale","9b99372fdc7340288a3c1fbd9e84480ca2ff3deb1ef61fb8d19f6990e3695b16"),new Pin("onnx::MatMul_9873_zero_point","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef"),new Pin("b.encoders.2.encoder.layers.1.feed_forward2.in_proj.bias","bd4efe18af4f110be8d0b303805e621272dcd15141f3f7949a86d5a7777f156b")),
        1649 => new(1024,384,new Pin("onnx::MatMul_9874_quantized","58a1278c6e8e0665827420297beb716b070016a0ee50debf1ab971f6b5157bf7"),"c98fc3abced495cddef328637bacb6c045a779092bd34ee1ec561bcfc3024378",new Pin("onnx::MatMul_9874_scale","ac1b0e614e7383c2b3f23c9861c8cf384ea81450911db2fa876ed0f2d5e783af"),new Pin("onnx::MatMul_9874_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.1.feed_forward2.out_proj.bias","832146c3e6a34031ecd28a79dc80912ea7e4696e5e8fa713b8754c2d2467006b")),
        1655 => new(384,48,new Pin("onnx::MatMul_9875_quantized","51ae9455bdfd6e0a85a1d379d10b2fac08a34cc1fc1f9b2de659e126f41876ad"),"34e6c857bd90c657c1f76323e58eb54ce34bdeb7e7e15a4b5633c7b3177da542",new Pin("onnx::MatMul_9875_scale","80833081257dabe3d511725c50fa46dbf20ff4222392ef41eb0ab197ec26f7a5"),new Pin("onnx::MatMul_9875_zero_point","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),new Pin("b.encoders.2.encoder.layers.1.self_attn2.in_proj.bias","813a387b1b75c56f07d2adfa5a7eb18c21ec9f7bdf9fe7b9bad59d391c5dcef3")),
        1673 => new(48,384,new Pin("onnx::MatMul_9877_quantized","1b09e4ce59a1e787eff172a5055b5a1c3afcacbd506c2c396f64c36486ef5fd5"),"239fb70fe6690ca7096ec40927e704db0c8e21b01f80272741fe4d404088e79c",new Pin("onnx::MatMul_9877_scale","3f7f3a7d303bbe2c490ab54ccb3f2c8c4901fffedbda8ddb223147a796b098a9"),new Pin("onnx::MatMul_9877_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.1.self_attn2.out_proj.bias","35a163f2533e040482133afc8ff5e9776373a234edd9b2676842a0d113f47a77")),
        1676 => new(384,768,new Pin("onnx::MatMul_9878_quantized","79c981b90f462157a8f957b4d79147b1b6d2942293eb96f9c8ee0acc71548e5d"),"71e9e4e217e318478da907d624efb36f5653756def53b1b19f326f6469078ae1",new Pin("onnx::MatMul_9878_scale","35baff9b4ecfcbf108ad3677c17983e1aa618e16974fc6886af79730fdb10969"),new Pin("onnx::MatMul_9878_zero_point","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),new Pin("b.encoders.2.encoder.layers.1.conv_module2.in_proj.bias","b6900df15c164819dc514fc39cc61bfccbf932cddad46f69656978fab6f052e5")),
        1703 => new(384,384,new Pin("onnx::MatMul_9879_quantized","b4ddef6e3429634830716255abee7af8d9d1fd661b339a4636435d71c40255fc"),"4d28a257d61ee48108ec1efa3a859e7baa770648cc7febe4e8f24232eb17d7c5",new Pin("onnx::MatMul_9879_scale","393bf0cae94236e5a61dbabc29a687061095eb1f04e2c3ea7d60d46f1a1770f3"),new Pin("onnx::MatMul_9879_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.1.conv_module2.out_proj.bias","56eb4c49616675dcf0236a01059b8ffb6629a03111803742f3d01ec193051ef4")),
        1706 => new(384,1280,new Pin("onnx::MatMul_9880_quantized","1a74ee1a78a9274faab3a8551166e53d9d7ddb7720b59afeb3d9db9f5486a0e2"),"20033a0a059277cba4362a756e81495bcb346035abb7e94a18103b8b1588d238",new Pin("onnx::MatMul_9880_scale","ce592ab92ea1e0df772471b28a92d2507c3f6ce04f953152efea983bba4375ea"),new Pin("onnx::MatMul_9880_zero_point","bfe492baf731a0dbf6e1e050f5bc3fe8c1b049383194dcdf82f023bfa409f462"),new Pin("b.encoders.2.encoder.layers.1.feed_forward3.in_proj.bias","104a4b385b7828d9f8ccbb26979d00eed98e43eea6706efd28ddf1fb68af2239")),
        1717 => new(1280,384,new Pin("onnx::MatMul_9881_quantized","ab971cb0e17a2fee641a58af1dee8fcda663ae972e6f045c7cf817433600ddac"),"869f30a60f7b0199c1a7fcb947915f7d6ea9cacbc4da8be1f4b83de8bdd88d38",new Pin("onnx::MatMul_9881_scale","76b472f3060cb60d46fdfad702161b6682d9fe477842221d6894cafb63c98e8b"),new Pin("onnx::MatMul_9881_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.1.feed_forward3.out_proj.bias","4e1c75ce5dcd51152ead7f656ca99ae812476b6a978d92b5acaf21315f580f17")),
        1730 => new(384,768,new Pin("onnx::MatMul_9908_quantized","d639e8a63b147d8a44016dd53c2ab6dc922d32fee9f2c4be3e7be9dd590586c2"),"6a8857e8e57a9f58d3781dacfb18273f58b43783eeeabf22da223320a6e70d62",new Pin("onnx::MatMul_9908_scale","421b4a590451318c943f58567868ec4710375ce15eaf8188b552154918960398"),new Pin("onnx::MatMul_9908_zero_point","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),new Pin("b.encoders.2.encoder.layers.2.feed_forward1.in_proj.bias","7cf1c4647324469e2db38bc047acc0076e4002968feef101cad51a9eb9b33d16")),
        1741 => new(768,384,new Pin("onnx::MatMul_9909_quantized","59596afed331a328af41dfb30296160585e727afed774173d5f76f76c543532e"),"ace8fb35f672662cd02bd7daf01909ef0265c61680ac7a8a09c17ac8d6b14544",new Pin("onnx::MatMul_9909_scale","92aadd59103c0e10f1f0faa5e640506fb43b0143ae3ef5a0a40613a3d0912459"),new Pin("onnx::MatMul_9909_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.2.feed_forward1.out_proj.bias","f7b769742bdbb027343c9960f9f55b92ff1ba4a7cce43f3affff09289860178e")),
        1744 => new(384,864,new Pin("onnx::MatMul_9914_quantized","62610c1542f210959d5be610b091c609756f550341d581384fe61a9da035a0e1"),"c42a84f87a412985e70167cb885f4b375d0fa7408485dd3be6101ab1765098d9",new Pin("onnx::MatMul_9914_scale","a55afc3162a985215fdaca561bc0681bf175be68c4b27038741e47bcaccf2002"),new Pin("onnx::MatMul_9914_zero_point","0ed9e26c3f1435e498beb2369bdf5a04a7fe4f0e302068ef2c308e1ff872b5f7"),new Pin("b.encoders.2.encoder.layers.2.nonlin_attention.in_proj.bias","21956daf82d96feff6b2c044ce348d7719943f99e863cbce0dd39de60532f7ad")),
        1767 => new(48,16,new Pin("onnx::MatMul_9901_quantized","e2a77a35bcc79615a2c52341b368477a80dafe9df0caf2bbd508fd80c94e5c21"),"14f50e4282bda0d0ed30410e5ccaae2ec62f45420ee50d7d831dd5c530afa852",new Pin("onnx::MatMul_9901_scale","5344c6d2fe01114b12a1cfa42f028971f641801a03cbfb5f8559f8b5f17b0a11"),new Pin("onnx::MatMul_9901_zero_point","374708fff7719dd5979ec875d56cd2286f6d3cf7ec317a3b25632aab28ec37bb"),null),
        1768 => new(384,272,new Pin("onnx::MatMul_9882_quantized","ccd7ad8730fe0a1f4389adf1aaa9babb6a557ce6fde65e275859150f8bb9ff91"),"5d4ad47fb16201544ee7941c17cbce45c9d1c61e3f95395212cd00a06994aa21",new Pin("onnx::MatMul_9882_scale","b5bce3b774a23e34e35a31275d7214964b23fd31fe3c407767d56ee5189a4e1b"),new Pin("onnx::MatMul_9882_zero_point","e4d879a3407de578f579dfab4366fcea75a6649c683d9efe4f056f6505437574"),new Pin("b.encoders.2.encoder.layers.2.self_attn_weights.in_proj.bias","301d7a41a1c92f10ec854b8f5012cc109a4fb99e6af8b32973559633cf2d4eec")),
        1834 => new(288,384,new Pin("onnx::MatMul_9918_quantized","5be1d706e27307101cc03f99ac5219d3f0f9861a7ff8e316b40876eff929d9da"),"a72581ca0ff26c1993cf4827a384be9e597826fbe5284021502455b928d40506",new Pin("onnx::MatMul_9918_scale","16c45c22dd60a054553aba189388d30b17fe3a7ad8143c53a57eb15a2692949a"),new Pin("onnx::MatMul_9918_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.2.nonlin_attention.out_proj.bias","5e9395bfdaec03174c638e39284976dd323202de7ed1365d45424dc09f2bc0a0")),
        1837 => new(384,48,new Pin("onnx::MatMul_9919_quantized","3b12630638553cd2d600a8c763ae46453d392318339f2725391da8ede06b28ae"),"4035db30f2feb4eb1d4f453799a08a00993ec012d0ed23643a8964bfab2c5331",new Pin("onnx::MatMul_9919_scale","4a4ebd2ca81986b6320c2d4563426b64d17eea206eae329270db69b09b1903c1"),new Pin("onnx::MatMul_9919_zero_point","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),new Pin("b.encoders.2.encoder.layers.2.self_attn1.in_proj.bias","1e32455fb4c98df2e5655c57061f8d1a1153678eca2a22dbba247eef0c3c2f85")),
        1858 => new(48,384,new Pin("onnx::MatMul_9921_quantized","735189c2b8e4bd88e4c0de3895670c4b26389f38ccfe0cc4eebd84bac07288de"),"1c41b5c9ec6214fb86bacc6c8535c3785827d57146858631ecad246c5eac5c24",new Pin("onnx::MatMul_9921_scale","e07ba54e0be21171d6a514aedefa1a3892c48f4d7af654b5ab7e44911cd44646"),new Pin("onnx::MatMul_9921_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.2.self_attn1.out_proj.bias","74944c328d97b9cd4196b6bac38c2c85e9a020fcb891e3194b29e321c86b7500")),
        1861 => new(384,768,new Pin("onnx::MatMul_9922_quantized","1af00e98af622a727979a2c4122a4994b3a49936580be17a199dfd43eea593ee"),"0904feae71b6be51caa487a763afb4a065e5bda440b27d4dcb067f477bb1ec1e",new Pin("onnx::MatMul_9922_scale","6f61d2c493a9d791e16e4d64c287d8407ef04b54bf4fddd15922d2541599348b"),new Pin("onnx::MatMul_9922_zero_point","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),new Pin("b.encoders.2.encoder.layers.2.conv_module1.in_proj.bias","72fc3ce79832d587b49a5c0d0e77d1cea5036867dad39c37082508580f4fa589")),
        1888 => new(384,384,new Pin("onnx::MatMul_9923_quantized","e021530a80233ea251974462ce79dc089d1c1291aedf5e6c34f0b1d94b0d0bb7"),"574e79d84b79a28abb533c7da927dc1b6ded9e6977d0d4da71cc8fcac869d80b",new Pin("onnx::MatMul_9923_scale","054a4260a5b66a7712459356a5630e0aa2445e4c8286bde766c3f80bfe7268eb"),new Pin("onnx::MatMul_9923_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.2.conv_module1.out_proj.bias","ea6e694afb1b95a44cfbd523939b27789a2f0ef6948550e1e831c5532851d874")),
        1891 => new(384,1024,new Pin("onnx::MatMul_9924_quantized","a5c9a4d27a9075e46dc53c8eab3ed17fd142d1deac714a9eec657dca5f7f04f9"),"57f8bdfe7cd85b5679ce80fae381b29e27a76cda92d7784b6418b54779558185",new Pin("onnx::MatMul_9924_scale","67d791dd40c02338e259f71fcc8ef9615e4789598fcee28a970e29427a9ef704"),new Pin("onnx::MatMul_9924_zero_point","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef"),new Pin("b.encoders.2.encoder.layers.2.feed_forward2.in_proj.bias","b2abd696f6ebc9915000d8a29f873a6c709d55d259c9804469c28a85bd4be9f5")),
        1902 => new(1024,384,new Pin("onnx::MatMul_9925_quantized","c3ef8b2743b53736e2398f1ffe2a221c76bab5175e4b96719e7391fe0904555e"),"59bc3cc4fc63bc1d8a0d36ba7e2b02d7f1c9b9bdf9d90c8202fe0cd645fdd822",new Pin("onnx::MatMul_9925_scale","720956146782c75a80ee0296803842908071e08344fecf6eee2f61221db97e82"),new Pin("onnx::MatMul_9925_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.2.feed_forward2.out_proj.bias","87ea80f7a021fe449e5839587ecfa3c7080bb8fe02e580c6b738ced08eba6516")),
        1908 => new(384,48,new Pin("onnx::MatMul_9926_quantized","dddcd16e548ca2ead2cebeade8ffc016bb77c2f3a2c8bfce133de8651e958737"),"220733f2ed0cd2e3da1972c25880092c6a4e92e1b3aadcd23da63497cfcbda48",new Pin("onnx::MatMul_9926_scale","fc14be94f0133b264b8a75a1532a1a66e213167dd30c1524ef0856471c055adb"),new Pin("onnx::MatMul_9926_zero_point","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),new Pin("b.encoders.2.encoder.layers.2.self_attn2.in_proj.bias","1ca4a8d527e95fa2a228f8207322b34b8db0328a0ebdb14d9832aee96a02bd21")),
        1926 => new(48,384,new Pin("onnx::MatMul_9928_quantized","33774c6aa2020133dc8e189b5351a9229fe7aca948ee6f1992ada797f00369d9"),"91592e4f3cd79e121f0bff916e9e5cc061b59bc426f67afb85a6f6e924cf3152",new Pin("onnx::MatMul_9928_scale","134cfe4933639934f7706cd7971fbfe295e0105a0f742a9796fbe614eee66f61"),new Pin("onnx::MatMul_9928_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.2.self_attn2.out_proj.bias","d71fb0116161d46707b956cb6cbe526a4959cc115e561d0c77cc7738a5709d3b")),
        1929 => new(384,768,new Pin("onnx::MatMul_9929_quantized","844818291eeb9355bac11ebc207f40e3801932b8bbae28346ec8b0eeed35237c"),"02c319da50f8e6ab292dcc809733f91271fd4da9b20d7e0946c1ba7e35ce07ce",new Pin("onnx::MatMul_9929_scale","87001341ff22c3b80d9ec8970e012400ae98194aedae5b8f1f0d6a352d3d1a90"),new Pin("onnx::MatMul_9929_zero_point","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),new Pin("b.encoders.2.encoder.layers.2.conv_module2.in_proj.bias","ae857ae0a0cb5391af67e91f05774eac06235bd2ba4099185dfff9c32cecda4a")),
        1956 => new(384,384,new Pin("onnx::MatMul_9930_quantized","8597449cddd8fcae41bb34f1df4915ed5a9bb455ca64b623894cbfe467e993ea"),"ecab37fcc0e7e796e9d072045388379e793dc53992e622f87fe9bf1e2f9f7fa9",new Pin("onnx::MatMul_9930_scale","5e444298fc8e95ec3f5f1aaf5f0fc94085696da2f893e842a072cc2b5dc22efd"),new Pin("onnx::MatMul_9930_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.2.conv_module2.out_proj.bias","1cc5165dc87e5594d6cd178f55f79d2ea6589577a7d4cff13010e220c5ebe0cf")),
        1959 => new(384,1280,new Pin("onnx::MatMul_9931_quantized","b91700d42d4f4333843342c55b60fd193140cae5575cefff006c8d4278d1b2fd"),"c908c345261dfa4e55f0b49adfe7a3babdce26cd81b408bce47d26b335a53071",new Pin("onnx::MatMul_9931_scale","6294c7b1d137e5c2889f7da9a03686ecc62b6ce5ec90730b19c4d9e67996877d"),new Pin("onnx::MatMul_9931_zero_point","bfe492baf731a0dbf6e1e050f5bc3fe8c1b049383194dcdf82f023bfa409f462"),new Pin("b.encoders.2.encoder.layers.2.feed_forward3.in_proj.bias","4e3556668e144344dd0becc39af26abe046f9aa59bd02b07ddacc8ed10718b7a")),
        1970 => new(1280,384,new Pin("onnx::MatMul_9932_quantized","3c7e70505d69a71ede963ac7128f4b83287c0d74291fac31f91d3cfa3d9610f5"),"d1c8ff7a63062560338c8fe62cbf111bcadfae0d29e66d20b324df8a61b15c68",new Pin("onnx::MatMul_9932_scale","9f3f558c395c99f64037556fa814c5eb6d13256608100b5975be2515c1518b4b"),new Pin("onnx::MatMul_9932_zero_point","a1a4f5721c1c4610af7f71078f3a68c330536d679803b0e0507ee8dc10c5dfca"),new Pin("b.encoders.2.encoder.layers.2.feed_forward3.out_proj.bias","0c66ef71c8a04204bfdf45c3d02d503f46a890ba414b775fe0c7949c60d938d4")),
        _=>throw new ArgumentOutOfRangeException(nameof(node),"Unknown stage2 affine node.")
    };
    private static float[] Floats(PeelPinnedModelTensors t,Pin p,params int[] shape)
        =>PeelDirectTensorLayouts.Floats(t,p.Name,p.Sha,shape);
    internal static Affine LoadAffine(PeelPinnedModelTensors t,int node)
    {
        ArgumentNullException.ThrowIfNull(t);var a=Identity(node);
        _=PeelDirectTensorLayouts.Require(t,a.Z.Name,PeelTensorType.Int8,a.Z.Sha,a.Out);
        var w=PeelDirectTensorLayouts.Matrix(t,a.W.Name,a.Z.Name,a.In,a.Out,a.W.Sha,a.Normalized);
        var s=Floats(t,a.S,a.Out);
        foreach(sbyte v in w)if(v==-128)throw new InvalidDataException("Stage2 invalid signed weight.");
        foreach(float v in s)if(!(v>0))throw new InvalidDataException("Stage2 invalid scale.");
        var b=a.B is Pin bp?Floats(t,bp,a.Out):Array.Empty<float>();
        return new(a.In,a.Out,w,s,b);
    }
    internal static (float[] W,float[] B) Depthwise(PeelPinnedModelTensors t,int node)
    {
        (Pin w,string normalized,Pin b)=node switch
        {
            1371 => (new Pin("b.encoders.2.encoder.layers.0.conv_module1.depthwise_conv.weight","8b445626d8207311f72ad966eb1fc37c062a83cf9cc359ceec8c7e3ceb5d8c73"),"9a2f2e0f3869ff40b0c2a5a9725b63fcb4f983cf10bbc1938f0539b6900e68ad",new Pin("b.encoders.2.encoder.layers.0.conv_module1.depthwise_conv.bias","b7055229d3e36471f3b1b8da83c847730b43d7a70d174ec5eb207a2f0097cbe3")),
            1439 => (new Pin("b.encoders.2.encoder.layers.0.conv_module2.depthwise_conv.weight","c8b534af5b60646539254df64c3d075f80cf8c09ffac60dd4a205f1fdd34d6e7"),"91d4046f5c5ace6a1825bbe6ca5fdcbe1b212bf25c57afa1e9be582d17c4b0ae",new Pin("b.encoders.2.encoder.layers.0.conv_module2.depthwise_conv.bias","6bd0ca5588548e24f2e3a6a872c963059deba202e8bb7c313f6e5d49c39c467d")),
            1624 => (new Pin("b.encoders.2.encoder.layers.1.conv_module1.depthwise_conv.weight","24df9afebc3df8b5ce1128b7a330c3b2e84c28ab0609200e3c1ca77fb58c1ef8"),"7db970508816bd99944bbe942ef2e6cdcfa6461b4b1884949f5d648503bc8403",new Pin("b.encoders.2.encoder.layers.1.conv_module1.depthwise_conv.bias","db108e8742b076c263ef43ad40eb3812e34a90ee2c48408d4eb1d82d470ffd18")),
            1692 => (new Pin("b.encoders.2.encoder.layers.1.conv_module2.depthwise_conv.weight","c694b4f2a58713db5f678bea55b9e5da5364822cd165afc29dee29ff1c463ea3"),"e7f4345f3d105f21bc2c692ecf4fbd172d20bafd2f46cb7c26f4b3397f779344",new Pin("b.encoders.2.encoder.layers.1.conv_module2.depthwise_conv.bias","a6ea84175829e2458dd30b386fa7fdf08ca22bd6e1cf01475d64df7b9dbee6ea")),
            1877 => (new Pin("b.encoders.2.encoder.layers.2.conv_module1.depthwise_conv.weight","8166fd18910208e85539d57600817b10d8e5ca18be3a2c6886db570c5af0c051"),"246b83b744f7066c49db04cf628dfef69b06e1734fcb44e5c5a49537cc3513b1",new Pin("b.encoders.2.encoder.layers.2.conv_module1.depthwise_conv.bias","047c21b45b9a3d3216a9164c429b32fd1782754cc0c65bf0d0069841116c27e8")),
            1945 => (new Pin("b.encoders.2.encoder.layers.2.conv_module2.depthwise_conv.weight","263c670b5a59261a231d77979d6491c4079ac3d4caabff412a3769a03a92d15b"),"35a89142f2b8cc63768a2bcee1d979d4f2b7b79e4aec705a826377900eb3f048",new Pin("b.encoders.2.encoder.layers.2.conv_module2.depthwise_conv.bias","0bdf492f2936b24d6dde4684d6cdd480d2db6f2fa363dee6da0c7e785b33aebf")),
            _=>throw new ArgumentOutOfRangeException(nameof(node))
        };
        if(!BitConverter.IsLittleEndian)throw new PlatformNotSupportedException("Pinned little-endian depthwise layout.");
        const int C=384,K=15;
        return(PeelDirectTensorLayouts.Depthwise(t,w.Name,C,K,w.Sha,normalized),Floats(t,b,C));
    }
    internal static float[] Midpoint(PeelPinnedModelTensors t,int node)=>Floats(t,node switch
    {
        1399 => new Pin("b.encoders.2.encoder.layers.0.bypass_mid.bypass_scale","f72c14cf52abd6ee352519737071394bffa6485afcadbb18300be5efaf9cae3a"),
        1652 => new Pin("b.encoders.2.encoder.layers.1.bypass_mid.bypass_scale","8a22ad4ec88c1240bf27d2f6d47e3d7c698e23a3cff9248f0a318638e85f8dbd"),
        1905 => new Pin("b.encoders.2.encoder.layers.2.bypass_mid.bypass_scale","bcb68a6d8d6356c4c33d5fc3a6f8053c26dbe69f131af89a902b187b3fc1c92b"),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    },384);
    internal static (float[] B,float S,float[] Y) Terminal(PeelPinnedModelTensors t,int node)
    {
        (Pin b,Pin s,Pin y)=node switch
        {
            1467 => (new Pin("b.encoders.2.encoder.layers.0.norm.bias","93b2dad0b37a413054055a089678ff5fe1cfc03d1d8f67e60f469710208c7aad"),new Pin("/b/2/encoder/0/norm/Exp_output_0","9439b66d6abeafe81734cc87bae8fc41968acba34e065d2469df31a7e2b8253b"),new Pin("b.encoders.2.encoder.layers.0.bypass.bypass_scale","fe2a8909d307bcc0dfd40a9c2ac1e3b3364040e6298bd17796edd30da7d72b78")),
            1720 => (new Pin("b.encoders.2.encoder.layers.1.norm.bias","456620f885cf0ec43e173e9ea2ce28b1fe9032b9a11f236a88bd1576b3248f99"),new Pin("/b/2/encoder/1/norm/Exp_output_0","104c9e7162c15cd6c187095f2676c7171491883e3a1c9f43194d199d11a9cb96"),new Pin("b.encoders.2.encoder.layers.1.bypass.bypass_scale","e5041627889ab3b89a4d3bfe97dd1b315092ca6cde2a0838036c5cf2092fcc92")),
            1973 => (new Pin("b.encoders.2.encoder.layers.2.norm.bias","3e51c67bff3d5a2b1251052e1ab38adc4244a79ee41e5079719201e6cc18812d"),new Pin("/b/2/encoder/2/norm/Exp_output_0","8c46ac62814cd04fb54258cc163aea1ae5cb054d9755c4bc7767d8dcb0a61bcb"),new Pin("b.encoders.2.encoder.layers.2.bypass.bypass_scale","a8229590465869e701b74a4fd9d691b9f3c474acbd78b6a0b967bfa0a35f34c9")),
            _=>throw new ArgumentOutOfRangeException(nameof(node))
        };
        return(Floats(t,b,384),Floats(t,s)[0],Floats(t,y,384));
    }
    internal static (int C,int Previous,int F,float[] W,float[] B) Transition(PeelPinnedModelTensors t,int stage)
    {
        (int c,int previous,int f,Pin w,Pin b)=stage switch
        {
            3 => (512,384,8,new Pin("onnx::Mul_9944","2eab2ada42b2dc6f0340c9d64676f64d48e428387591b005a3e9e0534e6ad1f8"),new Pin("b.encoders.3.out_combiner.bypass_scale","a3cd75a1f6242c0ddb73d7e993a837d794e1d5e9242987c4c511fe4aef74dc66")),
            _=>throw new ArgumentOutOfRangeException(nameof(stage))
        };
        return(c,previous,f,Floats(t,w,f,1,1),Floats(t,b,c));
    }
}

internal sealed partial class PeelFeedForward
{
    internal static PeelFeedForward LoadStage2Pinned(PeelPinnedModelTensors t,int node)
    {
        int h=node switch {1211 or 1477 or 1730=>768,1385 or 1638 or 1891=>1024,1453 or 1706 or 1959=>1280,_=>throw new ArgumentOutOfRangeException(nameof(node))};
        var a=PeelStage2TensorData.LoadAffine(t,node);var b=PeelStage2TensorData.LoadAffine(t,node+11);
        if(a.In!=384||a.Out!=h||b.In!=h||b.Out!=384)throw new InvalidDataException("Stage2 FF shapes.");
        return new(384,h,a.W,a.S,a.B,b.W,b.S,b.B);
    }
}
internal sealed partial class PeelMidpointBypass
{
    internal static PeelMidpointBypass LoadStage2Pinned(PeelPinnedModelTensors t,int node)
        =>new(node,384,PeelStage2TensorData.Midpoint(t,node));
}
internal sealed partial class PeelBlockTerminalNorm
{
    internal static PeelBlockTerminalNorm LoadStage2Pinned(PeelPinnedModelTensors t,int node)
    {
        var z=PeelStage2TensorData.Terminal(t,node);return new(node,384,z.B,z.S,z.Y);
    }
}
internal sealed partial class PeelBlockFeedForwards
{
    internal static PeelBlockFeedForwards LoadStage2Pinned(PeelPinnedModelTensors t,int start)
    {
        (int f1,int f2,int f3,int mid,int term)=start switch
        {1210=>(1211,1385,1453,1399,1467),1476=>(1477,1638,1706,1652,1720),1729=>(1730,1891,1959,1905,1973),_=>throw new ArgumentOutOfRangeException(nameof(start))};
        return new(start,PeelFeedForward.LoadStage2Pinned(t,f1),PeelFeedForward.LoadStage2Pinned(t,f2),PeelFeedForward.LoadStage2Pinned(t,f3),PeelMidpointBypass.LoadStage2Pinned(t,mid),PeelBlockTerminalNorm.LoadStage2Pinned(t,term));
    }
}
internal sealed partial class PeelQueryKeyProjection
{
    internal static PeelQueryKeyProjection LoadStage2Pinned(PeelPinnedModelTensors t,int layer)
    {
        int node=layer switch {4=>1259,5=>1515,6=>1768,_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage2TensorData.LoadAffine(t,node);if(a.In!=384||a.Out!=272)throw new InvalidDataException("Stage2 QKP shape.");
        return new(384,4,a.W,a.S,a.B);
    }
}
internal sealed partial class PeelCompactPositionalProjection
{
    internal static PeelCompactPositionalProjection LoadStage2Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,int layer)
    {
        ArgumentNullException.ThrowIfNull(bank);int node=layer switch {4=>1258,5=>1514,6=>1767,_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage2TensorData.LoadAffine(t,node);if(a.In!=48||a.Out!=16||a.B.Length!=0)throw new InvalidDataException("Stage2 positional shape.");
        return new(bank,a.W,a.S);
    }
}
internal sealed partial class PeelNonlinearAttention
{
    internal static PeelNonlinearAttention LoadStage2Pinned(PeelPinnedModelTensors t,int layer)
    {
        (int i,int o)=layer switch {4=>(1225,1328),5=>(1491,1581),6=>(1744,1834),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage2TensorData.LoadAffine(t,i);var b=PeelStage2TensorData.LoadAffine(t,o);
        if(a.In!=384||a.Out!=864||b.In!=288||b.Out!=384)throw new InvalidDataException("Stage2 nonlinear shapes.");
        return new(384,a.W,a.S,a.B,b.W,b.S,b.B);
    }
}
internal sealed partial class PeelStandardAttention
{
    internal static PeelStandardAttention LoadStage2Pinned(PeelPinnedModelTensors t,int layer,int branch)
    {
        (int i,int o)=(layer,branch) switch {(4,0)=>(1331,1352),(4,1)=>(1402,1420),(5,0)=>(1584,1605),(5,1)=>(1655,1673),(6,0)=>(1837,1858),(6,1)=>(1908,1926),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage2TensorData.LoadAffine(t,i);var b=PeelStage2TensorData.LoadAffine(t,o);
        if(a.In!=384||a.Out!=48||b.In!=48||b.Out!=384)throw new InvalidDataException("Stage2 standard shapes.");
        return new(384,a.W,a.S,a.B,b.W,b.S,b.B);
    }
}
internal sealed partial class PeelConvAffine
{
    internal static PeelConvAffine LoadStage2Pinned(PeelPinnedModelTensors t,int node)
    {
        int outWidth=node switch {1355 or 1423 or 1608 or 1676 or 1861 or 1929=>768,1382 or 1450 or 1635 or 1703 or 1888 or 1956=>384,_=>throw new ArgumentOutOfRangeException(nameof(node))};
        var a=PeelStage2TensorData.LoadAffine(t,node);if(a.In!=384||a.Out!=outWidth)throw new InvalidDataException("Stage2 convolution affine shape.");
        return new(node,384,outWidth,a.W,a.S,a.B);
    }
}
internal sealed partial class PeelDepthwise
{
    internal static PeelDepthwise LoadStage2Pinned(PeelPinnedModelTensors t,int node)
    {
        var a=PeelStage2TensorData.Depthwise(t,node);return new(node,384,15,a.W,a.B);
    }
}
internal sealed partial class PeelConvReferenceStage0
{
    internal static PeelConvReferenceStage0 LoadStage2Pinned(PeelPinnedModelTensors t,int layer,int branch)
    {
        (int i,int o,int d,int r)=(layer,branch) switch
        {(4,0)=>(1355,1382,1371,1384),(4,1)=>(1423,1450,1439,1452),(5,0)=>(1608,1635,1624,1637),(5,1)=>(1676,1703,1692,1705),(6,0)=>(1861,1888,1877,1890),(6,1)=>(1929,1956,1945,1958),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        return new(384,15,PeelConvAffine.LoadStage2Pinned(t,i),PeelConvAffine.LoadStage2Pinned(t,o),PeelDepthwise.LoadStage2Pinned(t,d),i,o,d,r);
    }
}
internal sealed partial class PeelStage0AttentionConvLayer
{
    internal static PeelStage0AttentionConvLayer LoadStage2Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,int layer)
    {
        if(layer!=4&&layer!=5&&layer!=6)throw new ArgumentOutOfRangeException(nameof(layer));
        ArgumentNullException.ThrowIfNull(bank);
        return new(layer,PeelQueryKeyProjection.LoadStage2Pinned(t,layer),PeelCompactPositionalProjection.LoadStage2Pinned(t,bank,layer),
            PeelNonlinearAttention.LoadStage2Pinned(t,layer),PeelStandardAttention.LoadStage2Pinned(t,layer,0),PeelStandardAttention.LoadStage2Pinned(t,layer,1),
            PeelConvReferenceStage0.LoadStage2Pinned(t,layer,0),PeelConvReferenceStage0.LoadStage2Pinned(t,layer,1));
    }
}
internal sealed partial class PeelEncoderTransition
{
    internal static PeelEncoderTransition LoadStage2Pinned(PeelPinnedModelTensors t,int stage)
    {
        var a=PeelStage2TensorData.Transition(t,stage);return new(stage,a.C,a.Previous,a.F,a.W,a.B);
    }
}
