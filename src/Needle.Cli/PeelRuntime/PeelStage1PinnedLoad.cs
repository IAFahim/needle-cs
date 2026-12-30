using System;
using System.IO;
namespace Needle.Experimental.Peel;

internal static class PeelStage1TensorData
{
    private readonly record struct Pin(string Name,string Sha);
    private readonly record struct AffineSpec(int In,int Out,Pin W,string Normalized,Pin S,Pin Z,Pin? B);
    internal readonly record struct Affine(int In,int Out,sbyte[] W,float[] S,float[] B);
    private static AffineSpec Identity(int node)=>node switch
    {
        641 => new(256,576,new Pin("onnx::MatMul_9690_quantized","4fbb55127336e560cdb5638919acba5c156bd0bab879a6d02dc113b05e44f0d4"),"2c42ee334c1db0d42e76432c48ea347af01d4affee49231fccebf3446b7c63d0",new Pin("onnx::MatMul_9690_scale","1e517e828312e1acd0362a4726975d90b43f4660660e40a84f039cdfd1944dc6"),new Pin("onnx::MatMul_9690_zero_point","1a0295f4bf5986c5f74eca9153a6a4cb10b073a01a76ba4a457fd862c78966a4"),new Pin("b.encoders.1.encoder.layers.0.feed_forward1.in_proj.bias","2c45e11910da2973f75b0153157e877d1fb501103d109b442778644611903614")),
        652 => new(576,256,new Pin("onnx::MatMul_9691_quantized","e12cb478785d641003dccd33ac8a79e359cd820e48180216f8cce72ae91a90a5"),"598c4524edb1e211308377e09686a36d9db85c816fc665a2a2e7e12795b9a2d4",new Pin("onnx::MatMul_9691_scale","1cf53e798e3cada950eeed97063c5a9e53aed6586739c5f8ddf2ba3eb2c7b034"),new Pin("onnx::MatMul_9691_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.0.feed_forward1.out_proj.bias","fbd909539ee40a821b53dc07e5e74931007cc04e3506c3986ac334939a5bd07d")),
        655 => new(256,576,new Pin("onnx::MatMul_9696_quantized","44255f8c1bb67ef60d22f9be6682cdfe7e5e6af92748e1ab8221bcac9428470c"),"9c3be6c47b1d2bc0f61422279f4d30965be043681dbb66cc9be2efcdcdcb7922",new Pin("onnx::MatMul_9696_scale","566a55e667244d384adeecf00fd3cb8c25eee13bd3f7945205aaeb849850592d"),new Pin("onnx::MatMul_9696_zero_point","1a0295f4bf5986c5f74eca9153a6a4cb10b073a01a76ba4a457fd862c78966a4"),new Pin("b.encoders.1.encoder.layers.0.nonlin_attention.in_proj.bias","10bf1ccd72cbf9d5efc919ef452a786f29e974d459c05a5ab3fe8f0feac64a8d")),
        688 => new(48,16,new Pin("onnx::MatMul_9683_quantized","53986d19395fb8faa38a98de104efba01a72147d90113067ee62b3133823afac"),"e47003e376b532380e79b3954ff30a046d98a91eda7582e36a821835fe760c3a",new Pin("onnx::MatMul_9683_scale","845bb48ae7bdcc0f62c5124ac8878a07161b55623f45cc48b4c49126381e66f6"),new Pin("onnx::MatMul_9683_zero_point","374708fff7719dd5979ec875d56cd2286f6d3cf7ec317a3b25632aab28ec37bb"),null),
        689 => new(256,272,new Pin("onnx::MatMul_9664_quantized","3dbd0a070cbf3d7617a637000c52e726b6e11e4ea866ba44a3245e25ef080d4a"),"fbad4dbb028cae59411dd47355e347884645f6a9816fae1339dfe71616f5f497",new Pin("onnx::MatMul_9664_scale","2873ce2f3985586fd875122ce3029adc08c23a92828e8ba51789c7e68cad529e"),new Pin("onnx::MatMul_9664_zero_point","e4d879a3407de578f579dfab4366fcea75a6649c683d9efe4f056f6505437574"),new Pin("b.encoders.1.encoder.layers.0.self_attn_weights.in_proj.bias","fc2ab8f8605448b02e72efc30ab6e9c01745f8e6022e4b6c4f024e202ac9d514")),
        759 => new(192,256,new Pin("onnx::MatMul_9700_quantized","40307d195dadc7a51b6374fa2a5c99c0646c65b75e5a8d0e089d46a2e64a2bb8"),"07758bcf9d192d49f33f1f3502a3d7e1bad2482f07fe9fddc306f093b9eedcfc",new Pin("onnx::MatMul_9700_scale","b7e57a37859b6818323edba2f779a92aba105eb782adc60c722f9b6ac813fab5"),new Pin("onnx::MatMul_9700_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.0.nonlin_attention.out_proj.bias","38c40bfca5747ae31414fe23793fe56d60ceba6709255b59443e1e519adfe9f0")),
        762 => new(256,48,new Pin("onnx::MatMul_9701_quantized","03daee25ad218525ba2f138eba6586db9ad7b280a8e1e2abd18412dc762295b9"),"564cc1235fec8b99ba68c52adf3e5fae9ed57aade1f109d125591ba637cb1e2c",new Pin("onnx::MatMul_9701_scale","2142043c694ffb0dbcfdf16bdddf9457c676c6d13e51025c9c417298cb8e0124"),new Pin("onnx::MatMul_9701_zero_point","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),new Pin("b.encoders.1.encoder.layers.0.self_attn1.in_proj.bias","a7fba0723a751d9725511a3b6ec7c3491247d33a55619368e5386ba7c8412b9f")),
        783 => new(48,256,new Pin("onnx::MatMul_9703_quantized","f926b173963b959b3980ad31ff5a888bc74b0786236b42994822d8ba8cf1e4fe"),"ef7ccd8aea9d0364a157525b8d2a8a6cbf14dd4ae650b8ded87b8fee32e04c2e",new Pin("onnx::MatMul_9703_scale","1aab90db605d6b1ad07de1b18c7028e42a26fe98b7c7e043e9aad63d22792c84"),new Pin("onnx::MatMul_9703_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.0.self_attn1.out_proj.bias","3874a998bfafe59d86548c0be186463e3f9eba201b5b67f57eefbfea4987ac04")),
        786 => new(256,512,new Pin("onnx::MatMul_9704_quantized","1e05387452dfc15183f8370d3dd1a5551ad78e831a59c91ad4e7c11722df4918"),"11c44237d7ef7768edb810f20dedf497d22ed85caa232fa93f451619a768bc33",new Pin("onnx::MatMul_9704_scale","df2e28153a42b3602268db86da92eb1595e3ae49cec0158e238e6ecc36fd6730"),new Pin("onnx::MatMul_9704_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560"),new Pin("b.encoders.1.encoder.layers.0.conv_module1.in_proj.bias","35f2f7563db68165bf9ec65c4181b4a67efb054f234cb3f4c2ff2a9b0fd745f4")),
        813 => new(256,256,new Pin("onnx::MatMul_9705_quantized","2ac7957110bb5c9fa2fbdaf79b4960fca0a45ef0110a840a06da8113bb39e195"),"57328e346d20ef0651a955bc443806b8e51edaae1c6b7b3a079b4ed56586a918",new Pin("onnx::MatMul_9705_scale","9a3c9ca71b26ce65d3a4a4beed5d363b6bf9048c95f1c34094420b31d9c41817"),new Pin("onnx::MatMul_9705_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.0.conv_module1.out_proj.bias","86e6c4d235048df0ef2f3ca4689d7b77ee7d29ecf4dfe1dc765eb1db32c2d981")),
        816 => new(256,768,new Pin("onnx::MatMul_9706_quantized","922519555d9a2c678d18950a1791b7e18fc724eddfb0e5a088f661e6e09d86ed"),"7b42c2eec5da5283cbf349078c5134b16248f5c7958313933c4d4cd0117eee60",new Pin("onnx::MatMul_9706_scale","ca89de7d6479dbd68221d37fc668f8609f42b4d69016a4caaf977e7d78cda621"),new Pin("onnx::MatMul_9706_zero_point","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),new Pin("b.encoders.1.encoder.layers.0.feed_forward2.in_proj.bias","63733644bb1cda12c061fcfa684fe5c84e96358a3bad61b37bc99971616836a4")),
        827 => new(768,256,new Pin("onnx::MatMul_9707_quantized","9077c35c5657941ec31860d3612685cb75cdeef450d93dfb422dd216fd50ddf7"),"75d735b8d7f8463c8461b814ad7ea86f8b4f719a4fb3d398dfddbcf558aca390",new Pin("onnx::MatMul_9707_scale","bdbba36c85d53bc7f240d990c48a01095a0fa9875d12985cd814b8f8f54cd1a4"),new Pin("onnx::MatMul_9707_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.0.feed_forward2.out_proj.bias","41ae9801b46ba1618aae295a320b11c8c4cab24fc1b297c6177acaa6ae8ec65e")),
        833 => new(256,48,new Pin("onnx::MatMul_9708_quantized","4e8824519be083d955f6cb608d9a59cb73d44788550b38aa25d384c15365fb5a"),"44670f00ebc2621146e04fbfbe080e760f32894cc9c971dee0f3c83b88fc7003",new Pin("onnx::MatMul_9708_scale","e7a09c8550f453822d70a7f5d84d0e8f1b0bf7fc57e638f4f5d46ef2c97b6c52"),new Pin("onnx::MatMul_9708_zero_point","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),new Pin("b.encoders.1.encoder.layers.0.self_attn2.in_proj.bias","f66d874d92d8a68f625f6366d8a6a7039c649a2c56cc8a90c6998a2b88c34629")),
        851 => new(48,256,new Pin("onnx::MatMul_9710_quantized","8e5c371ea149e2e8b4e7e8cfb17ea114226575879e2ffdee4e32191ae04e2017"),"bd321d2bf5deb57fd95999ed98ca559bd2086d031574d59e0178aad964b2f136",new Pin("onnx::MatMul_9710_scale","5a0f439d95e67fef44518796dfe898cf9185b85e919c19d559f23a2f9838fb6b"),new Pin("onnx::MatMul_9710_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.0.self_attn2.out_proj.bias","13fc86412814f4c4a4eab54d85eaaaa89ebd4992c05213dedcc5dd38841d2151")),
        854 => new(256,512,new Pin("onnx::MatMul_9711_quantized","8694b587cfba3f85227321bc5933e85ec53e12c2657b590f4ed1ccd8b915daf6"),"e3f649f4ac0514ef518f3a7b0e9f0e8d925cd1a4d4e3e14f0e7871433d2e9473",new Pin("onnx::MatMul_9711_scale","638ef22ec799489357ab76df3364577c59377d68132c3093d33a1ba6ddd04c78"),new Pin("onnx::MatMul_9711_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560"),new Pin("b.encoders.1.encoder.layers.0.conv_module2.in_proj.bias","679636ad6401fd478ef2290036003010138e850fb0a72f9de49db99d05531615")),
        881 => new(256,256,new Pin("onnx::MatMul_9712_quantized","a0896a557004ef7cdaa07a285065e1ae1ffaef2d046ec5e40c62a4d51df8acdd"),"08a8dbe5a7ddac7be8ac84d207ba22c35d7381447fe5245b741edca1e3e109ef",new Pin("onnx::MatMul_9712_scale","08d67b7c2272083e72f2d5315b7f853fecc842862459da42809a71bbbe0ed6ed"),new Pin("onnx::MatMul_9712_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.0.conv_module2.out_proj.bias","b92a67140ccc8b11457ae20ff1edaa56e7acd1b399c44b4d639e488e8aed49c9")),
        884 => new(256,960,new Pin("onnx::MatMul_9713_quantized","0fc47b6f51392dde2a4ad56ca3b4f3fbd1ca099d7fcc04c81cd90ca889e55cbf"),"8f5e8c110af1e7540de287a821b8f7ae27050d48245a3614ae0b59d738b66f01",new Pin("onnx::MatMul_9713_scale","3d154061d4e0eaaeeb6014cc3a71216f53c0553160840a56eb4300f7ab841a08"),new Pin("onnx::MatMul_9713_zero_point","3dc463a76fc170607c07b104c3cb531362ce7d6e10c1a34e0c0f370aeae08ce8"),new Pin("b.encoders.1.encoder.layers.0.feed_forward3.in_proj.bias","c2d1807ff5c270a6e80424293078094a3489672cf7c9aa61df2adab0db1f162b")),
        895 => new(960,256,new Pin("onnx::MatMul_9714_quantized","a78a5525521bf643e6c06ad7793fbc8729a7dc264f70f95c936f6ed3af749e9e"),"3d4eb81c73aaccf593cc3f86aeb0d2762c269d6cc1548b995294fa547b135926",new Pin("onnx::MatMul_9714_scale","5fb219fc2f315aae6e5e7cd71788cbd2786b015957f934280c51e9b827820816"),new Pin("onnx::MatMul_9714_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.0.feed_forward3.out_proj.bias","dfee295f21f8177a0b4da201f8eaff1feff696d0f46214537692d67e86876d37")),
        908 => new(256,576,new Pin("onnx::MatMul_9741_quantized","fc46ee5bb978187e3d759a207196310b6026c313455cd13db4da76365638b681"),"c94c2f1b33e82103101b45b7b7b46ccfcd1e240cc4c011b4222ca06c96a24945",new Pin("onnx::MatMul_9741_scale","9bf61e0897bfe75fc869ed13fd5f56b6b04180b48097ace5df3e879a7c15211d"),new Pin("onnx::MatMul_9741_zero_point","1a0295f4bf5986c5f74eca9153a6a4cb10b073a01a76ba4a457fd862c78966a4"),new Pin("b.encoders.1.encoder.layers.1.feed_forward1.in_proj.bias","5e7e91d14df683bf93f5ca8b1966c653fcc5c467ff294e29e462b5be966b3411")),
        919 => new(576,256,new Pin("onnx::MatMul_9742_quantized","c6d05be4958f333285f81957f78ff22abefc6e2dd1014aef08288e6987fe56d3"),"a22c8c7c9900ea1303b5a78289c512008435644c03a8a7f6641d5552c3dc9ae0",new Pin("onnx::MatMul_9742_scale","567999314d370945ac7d4a023d53ab33c73d1021a0fb3f254317b08124e3c109"),new Pin("onnx::MatMul_9742_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.1.feed_forward1.out_proj.bias","8881e4f541e491866dfd6cfda66f21208cc1bd52a57b101f1ecbbf1cf816a215")),
        922 => new(256,576,new Pin("onnx::MatMul_9747_quantized","f8b7e0494fccc2024cc5c27427126deb2a56c7a6fe872582148f3d92dc6f9dcb"),"7bee8b6ac194477511716361fe5f257b9010194cf9af91824e719ae0c4ce4bf7",new Pin("onnx::MatMul_9747_scale","ab1b5ae385bb6a6641bfabc8d00bf451387e93c6e6d5c1e9bb7ef6de0179ced4"),new Pin("onnx::MatMul_9747_zero_point","1a0295f4bf5986c5f74eca9153a6a4cb10b073a01a76ba4a457fd862c78966a4"),new Pin("b.encoders.1.encoder.layers.1.nonlin_attention.in_proj.bias","730b4f56585c376df7db4af0288da8be207435f2e3c535837a2ca133ba8f42cb")),
        945 => new(48,16,new Pin("onnx::MatMul_9734_quantized","3a5243c516763940f0e9730bdbca3d2b8f48f2c6da7d42239983d9c28a84a9d1"),"188471676d7a78292cbcefb0f88eaa0d184d52889a1a5675ebab775367cef1d7",new Pin("onnx::MatMul_9734_scale","f56e829502ebc822c089e2609ed309735992e2aeccc26354309742bf655e062a"),new Pin("onnx::MatMul_9734_zero_point","374708fff7719dd5979ec875d56cd2286f6d3cf7ec317a3b25632aab28ec37bb"),null),
        946 => new(256,272,new Pin("onnx::MatMul_9715_quantized","ff0829960a67fe17ccfa08a46d5a7c79954be0e6a2d3dce6c0d010c82c87f548"),"17747a756409cbce7576df5024f551bb481a316023a779206e1b2967276b093c",new Pin("onnx::MatMul_9715_scale","f37e91e6b3ea545fb80e760a0e0dc65caa0562656efe737a575bc43713d3b2aa"),new Pin("onnx::MatMul_9715_zero_point","e4d879a3407de578f579dfab4366fcea75a6649c683d9efe4f056f6505437574"),new Pin("b.encoders.1.encoder.layers.1.self_attn_weights.in_proj.bias","13c655e99c1aa51fa6ca2b333bab1683995b614103af7f2664b6ae5832fababf")),
        1012 => new(192,256,new Pin("onnx::MatMul_9751_quantized","54990c07308717ac2823278d7ac7b1114319890e5871c30abebbe5c3283bc000"),"2bc0c0cc94fc7f04b00bad8ffbca6e1b15250e185e2f1e9682d6bb625e59cd07",new Pin("onnx::MatMul_9751_scale","5762df21ce1b3d6d6060d64d9791a0d30a915f6aae5242ca13e21ab1c711c937"),new Pin("onnx::MatMul_9751_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.1.nonlin_attention.out_proj.bias","88beee1e8406949a394a6f146cc9fcc74b861fff88e562dd59fb330a3e3c756d")),
        1015 => new(256,48,new Pin("onnx::MatMul_9752_quantized","38323b05930a6d580475a1c65f37d6f20b3a6cdc5239dbd3125ffe64b0f6ba95"),"1a1c63f6b4693c301358e3cdd23a5a17fa6c6dccc89b92dfa438e29d776645cd",new Pin("onnx::MatMul_9752_scale","f7cdaf1f6e0c3afe64992bde983a212d8f837fbe7e329022399c6b3289a45dd1"),new Pin("onnx::MatMul_9752_zero_point","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),new Pin("b.encoders.1.encoder.layers.1.self_attn1.in_proj.bias","1694c159ca7df1aafd793c3d86acf59cffa37326c2c9c3a8d1c9c224ff799d03")),
        1036 => new(48,256,new Pin("onnx::MatMul_9754_quantized","2614ea44527f7dc2a328b4efac7fb518465a3a9c4c6fdac7b08daa8910ef9b33"),"b5dc3dd9f7b7145e6307aa7078660473df7c46e60ee4298eac201d879f52d296",new Pin("onnx::MatMul_9754_scale","2f713a7e1268a24b77868f7da005e861abc02b2d6344b5d8674efd48f289f15b"),new Pin("onnx::MatMul_9754_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.1.self_attn1.out_proj.bias","62b0adecac2c269e13293a88930c402207d4a9434a52cf8b4af4c4cd5d594152")),
        1039 => new(256,512,new Pin("onnx::MatMul_9755_quantized","a7f2608059f3b5ecf39d55b0e4683e4eaa08878cb951b237200f176899bf96c6"),"f1c752504c34a43d6aeb1a915ebfa9c1a3c4b19a8dd81788591d79151c335cd2",new Pin("onnx::MatMul_9755_scale","ab0fcb05bdad9938bbf8d1622f7ef4d1bbeabe27d6a1a77cf13b35f8267bac9e"),new Pin("onnx::MatMul_9755_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560"),new Pin("b.encoders.1.encoder.layers.1.conv_module1.in_proj.bias","a0aa7a1cf0fc798b19e5cd2b32d64fec73bcbe3b34917f1c01a5c9e25021066a")),
        1066 => new(256,256,new Pin("onnx::MatMul_9756_quantized","022509578724541c5bd26c03b821077808291b60e7bc4bd5410394dc82bff0a0"),"27b9c858d8b27278be8cd93dd62a521b359bb77ab56100d659053c2ac884eeb1",new Pin("onnx::MatMul_9756_scale","bf92cce0b73ce34de2856e5311bb3f903935b50a8a1b311f357113e8f62eac8e"),new Pin("onnx::MatMul_9756_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.1.conv_module1.out_proj.bias","b7a7e641564d1bd9f505c67a8c75d1f4a15a97468b763a3ba53c0bf3ff83ac2d")),
        1069 => new(256,768,new Pin("onnx::MatMul_9757_quantized","01b76c1c9ab151c68abe165996a324a9a3b8a424d4d17a2181750dce6516b064"),"4a8506cae5e67444ee1a1c86d29984b43ec5581bef9970725c6b3be508e610bc",new Pin("onnx::MatMul_9757_scale","8bc8ca5bb34ee68bddc98be3e1e3ee9f13ba7c823087b119eead986bea75d172"),new Pin("onnx::MatMul_9757_zero_point","ef115a0e0c15cdc41958ca46b5b14b456115f4baec5e3ca68599d2a8f435e3b8"),new Pin("b.encoders.1.encoder.layers.1.feed_forward2.in_proj.bias","507a58059c855bd0b127ad53decf973d00d54d3993882cd0b17ad5897891e45e")),
        1080 => new(768,256,new Pin("onnx::MatMul_9758_quantized","515fd06ce8b90994044d4524096583fb8aaab07501b3bb2d4f535a2f3522c6a5"),"b09972dbd7f4ee60040fec78a6d6b41b81b14b6d7527c076f199d2c119fa220f",new Pin("onnx::MatMul_9758_scale","1fbcb46f40b02eeb86d0070fdbfc889780644457fa81a45d385c99b7ddeef89e"),new Pin("onnx::MatMul_9758_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.1.feed_forward2.out_proj.bias","1ecfa6abac8184b7ecab6d6987b4ecdb367aa727bfdf1e7dfedd5e8e85017710")),
        1086 => new(256,48,new Pin("onnx::MatMul_9759_quantized","4a6fdcddef209907372c58fd8ea088990c4de1859e1e7429e5c6bd4d58d7bf4b"),"11d91580549e169a991ce71531f318163fa981aed3df75a4f0ea71762cdaaae6",new Pin("onnx::MatMul_9759_scale","ce27acded6d33448acf20f58d27a1ff0d8e7e5801261e3e69db03933d7e2fda4"),new Pin("onnx::MatMul_9759_zero_point","17b0761f87b081d5cf10757ccc89f12be355c70e2e29df288b65b30710dcbcd1"),new Pin("b.encoders.1.encoder.layers.1.self_attn2.in_proj.bias","19e24dfa1ca7f46089769a8e45cf89c8ccdd68220947a74dc0e2ce06110010b2")),
        1104 => new(48,256,new Pin("onnx::MatMul_9761_quantized","a04f539b194814bbd639f2d6158e6daf29f34c1a974ff9db78996570dd551cf5"),"1589c5f76aa87688143aeccb74bbf6b01bfc37397fc2f0560bd07ed2b5c4fe12",new Pin("onnx::MatMul_9761_scale","c4b562eee45baf5dfc9a1402bc413a0d65ee85247dc7d63acd225afbe1923d37"),new Pin("onnx::MatMul_9761_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.1.self_attn2.out_proj.bias","7aa32eb8e0f97d8b50e46586c3bbc39bd1a39218666955854bb7570b3f02bd91")),
        1107 => new(256,512,new Pin("onnx::MatMul_9762_quantized","028b6c54088ef7ffe32b73b9e5f14c50cd1d2b160317a1129edf4d1b070ea05c"),"ea097d889317146d929f14aedcead37fab3778130b9e6566aef973f4eec403e5",new Pin("onnx::MatMul_9762_scale","ed69a9468dd4802bf4e0bf1c657580f3bdec79a78f149744194bfa6b0adda0ba"),new Pin("onnx::MatMul_9762_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560"),new Pin("b.encoders.1.encoder.layers.1.conv_module2.in_proj.bias","53557495aec3ac6803e85f7b927688f20eb70113d774f67cf13bda13dad5d7b6")),
        1134 => new(256,256,new Pin("onnx::MatMul_9763_quantized","549f13edc4b08da24725ced593be8510c309fd105ea538133c8ff57b6d962404"),"a3cb7d57ed63f2bfaa2aae39b301c7be6533b5ee9e5aff00699977a5e212cbd9",new Pin("onnx::MatMul_9763_scale","d92904c8c22c670430af40ae3f6515d37c2a7d2f77aeead8da6e0aa813b5fa56"),new Pin("onnx::MatMul_9763_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.1.conv_module2.out_proj.bias","f221ed3c36fc03355e2af435d592e3a7ac8b2254340f32a1db509a6f51fb4893")),
        1137 => new(256,960,new Pin("onnx::MatMul_9764_quantized","77dce6b100629ee80a640c0fc91516f4cca0e5abf0b86d254aeb3342c397553d"),"b6bc2a261860e6810c4d6e0e482c4483a8ee8b6e280346b1db999b1ee480592d",new Pin("onnx::MatMul_9764_scale","6b067e0f39804d9f262c48d333cfdebb6f072389d5b6f4dd53729c9a5b0b631a"),new Pin("onnx::MatMul_9764_zero_point","3dc463a76fc170607c07b104c3cb531362ce7d6e10c1a34e0c0f370aeae08ce8"),new Pin("b.encoders.1.encoder.layers.1.feed_forward3.in_proj.bias","05193d2c1f163007cbd5cfe07333aa9ee332b87845063acc669d1e55b376789e")),
        1148 => new(960,256,new Pin("onnx::MatMul_9765_quantized","2b90efe6663183828107856d6cf657a698a76ba0755f9f3b440a6e2cf9ebc908"),"dffe104b87d6af18ddb33d389f54a6d451efe2a83c360a8851fb5f83c7aa1062",new Pin("onnx::MatMul_9765_scale","08ee670c8fdda510be4b5b6392e3ee6300f0e471659493fdeb283c7ca1987911"),new Pin("onnx::MatMul_9765_zero_point","5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1"),new Pin("b.encoders.1.encoder.layers.1.feed_forward3.out_proj.bias","772a1dc77c64e4586effd484ea2c45dd8d7523c58ba75be4fea6ccfdad1c0457")),
        _=>throw new ArgumentOutOfRangeException(nameof(node),"Unknown stage1 affine node.")
    };
    private static float[] Floats(PeelPinnedModelTensors t,Pin p,params int[] shape)
        =>PeelDirectTensorLayouts.Floats(t,p.Name,p.Sha,shape);
    internal static Affine LoadAffine(PeelPinnedModelTensors t,int node)
    {
        ArgumentNullException.ThrowIfNull(t);var a=Identity(node);
        _=PeelDirectTensorLayouts.Require(t,a.Z.Name,PeelTensorType.Int8,a.Z.Sha,a.Out);
        var w=PeelDirectTensorLayouts.Matrix(t,a.W.Name,a.Z.Name,a.In,a.Out,a.W.Sha,a.Normalized);
        var s=Floats(t,a.S,a.Out);
        foreach(sbyte v in w)if(v==-128)throw new InvalidDataException("Stage1 invalid signed weight.");
        foreach(float v in s)if(!(v>0))throw new InvalidDataException("Stage1 invalid scale.");
        var b=a.B is Pin bp?Floats(t,bp,a.Out):Array.Empty<float>();
        return new(a.In,a.Out,w,s,b);
    }
    internal static (float[] W,float[] B) Depthwise(PeelPinnedModelTensors t,int node)
    {
        (Pin w,string normalized,Pin b)=node switch
        {
            802 => (new Pin("b.encoders.1.encoder.layers.0.conv_module1.depthwise_conv.weight","82b8d8aaffe53d27ad6c221af25a92b307e31792a0a8c5babd81b871e4535ebf"),"fa325b0de067d0d1fd391cebb912ee71e8e590ff5676e02e3b666bd0865d2a8b",new Pin("b.encoders.1.encoder.layers.0.conv_module1.depthwise_conv.bias","7e2e8778993629480203ea464b13aef9c8796b963c1f80b56942fd47db0f3233")),
            870 => (new Pin("b.encoders.1.encoder.layers.0.conv_module2.depthwise_conv.weight","fbdd492ff0ee240b892ee00461d8758258f8bda4210c2d5921e6792891833a71"),"72516b135621d19b9214a3d4a155e353b6b491561c0e945b225b09f773c031ac",new Pin("b.encoders.1.encoder.layers.0.conv_module2.depthwise_conv.bias","8ac955ad275813f96ee2d0363e7bd81837f9ddca228058857146f5c9d054e865")),
            1055 => (new Pin("b.encoders.1.encoder.layers.1.conv_module1.depthwise_conv.weight","88d85f411eb445eff76815963935215c0f4cad63b85e24a68e00add4393a8cc9"),"cb225e78b9cfbda790ca82df77722ebe998178db64e36e31bde792fdd8522345",new Pin("b.encoders.1.encoder.layers.1.conv_module1.depthwise_conv.bias","358d799f68b53a8935da834d443465fa76ed7bccf434f3114afc6b7fa7ca94fd")),
            1123 => (new Pin("b.encoders.1.encoder.layers.1.conv_module2.depthwise_conv.weight","f4fe474617b13cbe4c27170871a88e0b9c177b61dc97e4404442e7304c150d1f"),"5c6f72a155753fff7503f27de5a2c282315188b3b92580f98490b3ec32189c0e",new Pin("b.encoders.1.encoder.layers.1.conv_module2.depthwise_conv.bias","1ef6e828a8f14e9dd67c301959df0aef6c2397cbb82daa5448292a7e3d3268a0")),
            _=>throw new ArgumentOutOfRangeException(nameof(node))
        };
        if(!BitConverter.IsLittleEndian)throw new PlatformNotSupportedException("Pinned little-endian depthwise layout.");
        const int C=256,K=31;
        return(PeelDirectTensorLayouts.Depthwise(t,w.Name,C,K,w.Sha,normalized),Floats(t,b,C));
    }
    internal static float[] Midpoint(PeelPinnedModelTensors t,int node)=>Floats(t,node switch
    {
        830 => new Pin("b.encoders.1.encoder.layers.0.bypass_mid.bypass_scale","40ce819b0a05eb3add285fd6b7710899f569aeddbc05a6cffab5d92ec2cd09c4"),
        1083 => new Pin("b.encoders.1.encoder.layers.1.bypass_mid.bypass_scale","9e1ce83a9ddea12c24467902c44ca9819444b757792ce0ebd10da877a8b0e850"),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    },256);
    internal static (float[] B,float S,float[] Y) Terminal(PeelPinnedModelTensors t,int node)
    {
        (Pin b,Pin s,Pin y)=node switch
        {
            898 => (new Pin("b.encoders.1.encoder.layers.0.norm.bias","ab6e2f2da4d0df69803be61ac886ac28b2b18e4d49fbe342dfa64630da8a38a4"),new Pin("/b/1/encoder/0/norm/Exp_output_0","acafbf5c0f2f0712624e521698bcfe11b0b943a25e56afec86ab642c261bc7b0"),new Pin("b.encoders.1.encoder.layers.0.bypass.bypass_scale","ce3d0660f106f1d7f9a492ff6f3ca9a416e00cbf3ab9bac2252841fb37dc503d")),
            1151 => (new Pin("b.encoders.1.encoder.layers.1.norm.bias","3dc90cf85f155593eb6603ff6a0f9383cd1ba9f95891b4611a31cd8aaeebb25c"),new Pin("/b/1/encoder/1/norm/Exp_output_0","7806f153a4b5f14f37f338e1a810219ecda0c7d99025c85aacc975136211e543"),new Pin("b.encoders.1.encoder.layers.1.bypass.bypass_scale","3993ade6f1d33920f5f74b7222623fe893579a66205581ac09b408e23d1453ff")),
            _=>throw new ArgumentOutOfRangeException(nameof(node))
        };
        return(Floats(t,b,256),Floats(t,s)[0],Floats(t,y,256));
    }
    internal static (int C,int Previous,int F,float[] W,float[] B) Transition(PeelPinnedModelTensors t,int stage)
    {
        (int c,int previous,int f,Pin w,Pin b)=stage switch
        {
            1 => (256,192,2,new Pin("onnx::Mul_9661","251471d4053f8d4445b5434aed9bfbb7f12fe73394150b6765e398cb7c2c1538"),new Pin("b.encoders.1.out_combiner.bypass_scale","823897c4d61a86a25603636fbb9cdfc628da081bbe60ec640c6baa0406f32318")),
            2 => (384,256,4,new Pin("onnx::Mul_9777","821f98c1539404c3b638d27511c59851042c49b4c45d0b14076a11010b36c3d3"),new Pin("b.encoders.2.out_combiner.bypass_scale","cc7c84f6ded50faa5acbbd702fadb103850021718af8cf039b3341c4cc298da8")),
            _=>throw new ArgumentOutOfRangeException(nameof(stage))
        };
        return(c,previous,f,Floats(t,w,f,1,1),Floats(t,b,c));
    }
}

internal sealed partial class PeelFeedForward
{
    internal static PeelFeedForward LoadStage1Pinned(PeelPinnedModelTensors t,int node)
    {
        int h=node switch {641 or 908=>576,816 or 1069=>768,884 or 1137=>960,_=>throw new ArgumentOutOfRangeException(nameof(node))};
        var a=PeelStage1TensorData.LoadAffine(t,node);var b=PeelStage1TensorData.LoadAffine(t,node+11);
        if(a.In!=256||a.Out!=h||b.In!=h||b.Out!=256)throw new InvalidDataException("Stage1 FF shapes.");
        return new(256,h,a.W,a.S,a.B,b.W,b.S,b.B);
    }
}
internal sealed partial class PeelMidpointBypass
{
    internal static PeelMidpointBypass LoadStage1Pinned(PeelPinnedModelTensors t,int node)
        =>new(node,256,PeelStage1TensorData.Midpoint(t,node));
}
internal sealed partial class PeelBlockTerminalNorm
{
    internal static PeelBlockTerminalNorm LoadStage1Pinned(PeelPinnedModelTensors t,int node)
    {
        var z=PeelStage1TensorData.Terminal(t,node);return new(node,256,z.B,z.S,z.Y);
    }
}
internal sealed partial class PeelBlockFeedForwards
{
    internal static PeelBlockFeedForwards LoadStage1Pinned(PeelPinnedModelTensors t,int start)
    {
        (int f1,int f2,int f3,int mid,int term)=start switch
        {640=>(641,816,884,830,898),907=>(908,1069,1137,1083,1151),_=>throw new ArgumentOutOfRangeException(nameof(start))};
        return new(start,PeelFeedForward.LoadStage1Pinned(t,f1),PeelFeedForward.LoadStage1Pinned(t,f2),PeelFeedForward.LoadStage1Pinned(t,f3),PeelMidpointBypass.LoadStage1Pinned(t,mid),PeelBlockTerminalNorm.LoadStage1Pinned(t,term));
    }
}
internal sealed partial class PeelQueryKeyProjection
{
    internal static PeelQueryKeyProjection LoadStage1Pinned(PeelPinnedModelTensors t,int layer)
    {
        int node=layer switch {2=>689,3=>946,_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage1TensorData.LoadAffine(t,node);if(a.In!=256||a.Out!=272)throw new InvalidDataException("Stage1 QKP shape.");
        return new(256,4,a.W,a.S,a.B);
    }
}
internal sealed partial class PeelCompactPositionalProjection
{
    internal static PeelCompactPositionalProjection LoadStage1Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,int layer)
    {
        ArgumentNullException.ThrowIfNull(bank);int node=layer switch {2=>688,3=>945,_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage1TensorData.LoadAffine(t,node);if(a.In!=48||a.Out!=16||a.B.Length!=0)throw new InvalidDataException("Stage1 positional shape.");
        return new(bank,a.W,a.S);
    }
}
internal sealed partial class PeelNonlinearAttention
{
    internal static PeelNonlinearAttention LoadStage1Pinned(PeelPinnedModelTensors t,int layer)
    {
        (int i,int o)=layer switch {2=>(655,759),3=>(922,1012),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage1TensorData.LoadAffine(t,i);var b=PeelStage1TensorData.LoadAffine(t,o);
        if(a.In!=256||a.Out!=576||b.In!=192||b.Out!=256)throw new InvalidDataException("Stage1 nonlinear shapes.");
        return new(256,a.W,a.S,a.B,b.W,b.S,b.B);
    }
}
internal sealed partial class PeelStandardAttention
{
    internal static PeelStandardAttention LoadStage1Pinned(PeelPinnedModelTensors t,int layer,int branch)
    {
        (int i,int o)=(layer,branch) switch {(2,0)=>(762,783),(2,1)=>(833,851),(3,0)=>(1015,1036),(3,1)=>(1086,1104),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage1TensorData.LoadAffine(t,i);var b=PeelStage1TensorData.LoadAffine(t,o);
        if(a.In!=256||a.Out!=48||b.In!=48||b.Out!=256)throw new InvalidDataException("Stage1 standard shapes.");
        return new(256,a.W,a.S,a.B,b.W,b.S,b.B);
    }
}
internal sealed partial class PeelConvAffine
{
    internal static PeelConvAffine LoadStage1Pinned(PeelPinnedModelTensors t,int node)
    {
        int outWidth=node switch {786 or 854 or 1039 or 1107=>512,813 or 881 or 1066 or 1134=>256,_=>throw new ArgumentOutOfRangeException(nameof(node))};
        var a=PeelStage1TensorData.LoadAffine(t,node);if(a.In!=256||a.Out!=outWidth)throw new InvalidDataException("Stage1 convolution affine shape.");
        return new(node,256,outWidth,a.W,a.S,a.B);
    }
}
internal sealed partial class PeelDepthwise
{
    internal static PeelDepthwise LoadStage1Pinned(PeelPinnedModelTensors t,int node)
    {
        var a=PeelStage1TensorData.Depthwise(t,node);return new(node,256,31,a.W,a.B);
    }
}
internal sealed partial class PeelConvReferenceStage0
{
    internal static PeelConvReferenceStage0 LoadStage1Pinned(PeelPinnedModelTensors t,int layer,int branch)
    {
        (int i,int o,int d,int r)=(layer,branch) switch
        {(2,0)=>(786,813,802,815),(2,1)=>(854,881,870,883),(3,0)=>(1039,1066,1055,1068),(3,1)=>(1107,1134,1123,1136),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        return new(256,31,PeelConvAffine.LoadStage1Pinned(t,i),PeelConvAffine.LoadStage1Pinned(t,o),PeelDepthwise.LoadStage1Pinned(t,d),i,o,d,r);
    }
}
internal sealed partial class PeelStage0AttentionConvLayer
{
    internal static PeelStage0AttentionConvLayer LoadStage1Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,int layer)
    {
        if(layer!=2&&layer!=3)throw new ArgumentOutOfRangeException(nameof(layer));
        ArgumentNullException.ThrowIfNull(bank);
        return new(layer,PeelQueryKeyProjection.LoadStage1Pinned(t,layer),PeelCompactPositionalProjection.LoadStage1Pinned(t,bank,layer),
            PeelNonlinearAttention.LoadStage1Pinned(t,layer),PeelStandardAttention.LoadStage1Pinned(t,layer,0),PeelStandardAttention.LoadStage1Pinned(t,layer,1),
            PeelConvReferenceStage0.LoadStage1Pinned(t,layer,0),PeelConvReferenceStage0.LoadStage1Pinned(t,layer,1));
    }
}
internal sealed partial class PeelEncoderTransition
{
    internal static PeelEncoderTransition LoadStage1Pinned(PeelPinnedModelTensors t,int stage)
    {
        var a=PeelStage1TensorData.Transition(t,stage);return new(stage,a.C,a.Previous,a.F,a.W,a.B);
    }
}
