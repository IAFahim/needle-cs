using System;

namespace Needle.Experimental.Peel;

internal static partial class PeelStage3TailPinnedData
{
    private static Affine Load10(PeelPinnedModelTensors t,int node)=>node switch
    {
        2805=>Read(t,512,1152,
            "onnx::MatMul_10126_quantized","c14ec7f488c4dd9e515652215045b26724a5ca91471074d022dc26e8656a313d","f144249e25533a904e87a0c4ac5be30d2c2ca019fd62d78052629c39f1ff3c65",
            "onnx::MatMul_10126_zero_point","4cf9816ed1062189ff0c8d427fba5e912cc68fc9af76cf7f08fd255977de3b33",
            "onnx::MatMul_10126_scale","4464d2583fc4e520f479da35f37ab889752c87841c02859547bd795692704605",
            "b.encoders.3.encoder.layers.3.feed_forward1.in_proj.bias","aa81fe54b5c8145c3ea3b6295a3fab505dffe8e4b9e4e941abf966f7dac874c5","a996e2eeff62c8198b80a8839d8c322315fa552a5af39f59e498f81aa018b642"),
        2816=>Read(t,1152,512,
            "onnx::MatMul_10127_quantized","3380ad19b138dc18043d0a8e2922950700ef60349635cca4d19d772c5545c1cf","b32228fe6a170b453386f067215a06b7de84dc2a74226fd2343ef78040464b9e",
            "onnx::MatMul_10127_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10127_scale","a273065c8ae61658d65cdc63b52e29cbc33416e09216af089334b99862bad8a0",
            "b.encoders.3.encoder.layers.3.feed_forward1.out_proj.bias","e1f68ce6189163bb6154b26fb4216db49fd412c08f70b29b3ff94d48e8fa139e","0cd76c7f7cf5f91c4ceedf04b2a72982cf30a4e4147c9a94009bfc19b16cb402"),
        2819=>Read(t,512,1152,
            "onnx::MatMul_10132_quantized","35d1beecf54df0570243fed17f955c6b673327f020968217b6b3904539f3e3e6","cfc940b80f782c0feb799b2f3678f17193d9aa755833a49973ab2d545fac7516",
            "onnx::MatMul_10132_zero_point","4cf9816ed1062189ff0c8d427fba5e912cc68fc9af76cf7f08fd255977de3b33",
            "onnx::MatMul_10132_scale","6aa775fcdbde96ce5d05a5f9a3a03683eb8a3ba1828d810d8944a9cc34f0744c",
            "b.encoders.3.encoder.layers.3.nonlin_attention.in_proj.bias","9c44c599d8b7b9fa7365a16e9d692c45deb1b193e195d0bad665509efb6516e8","b908894e44ef619454fe360f7afea1e608174e97eed766f91c51a00b956dbd3c"),
        2842=>Read(t,48,32,
            "onnx::MatMul_10119_quantized","5752fb79f722b5674372dd6c7a156705827eb19b64777cef3f66f91efa74e0c9","eb4b659b8b43e966b8d69f48a5fd233d4382ed8d8373a4004e5b13b7ba58bb30",
            "onnx::MatMul_10119_zero_point","66687aadf862bd776c8fc18b8e9f8e20089714856ee233b3902a591d0d5f2925",
            "onnx::MatMul_10119_scale","80b5df2a4881034c694b876cfa042de9bd86808e38538b3a8c525f6e266d32cb",
            null,null,"29c59d94a8989def4f434b25d23a7ce9fade63d9164b12764374dc2eca4b863d"),
        2843=>Read(t,512,544,
            "onnx::MatMul_10100_quantized","fb54d37ce77bd9b89c0038c813c11941ca273b91f4a46e8f7699671cfd2cba66","0cb36d0afc0d0551871e811f1934072a5f83d048708bf9d91cdce1ff45dcfea3",
            "onnx::MatMul_10100_zero_point","44ddd2f478477ebd1c1cd5b99400af48cd46033c59173195f48870e608cec810",
            "onnx::MatMul_10100_scale","727fe78c013718514affea76685bd32d6975bba027ee5f8365b55761f6fa2a7f",
            "b.encoders.3.encoder.layers.3.self_attn_weights.in_proj.bias","5209c367cacd6f2e63c8c9bd0af2f2a3096c207b86a885f12f8b0a1b20257d4a","f107e2118cc30a9de670dbfc4d94a96fb9d8139aa9702b86496474e10c960345"),
        2909=>Read(t,384,512,
            "onnx::MatMul_10136_quantized","8838b5b243fecdebf76d8e4415401318a48da52bd45c6afaa90823e4dab516c3","1f848ab4e06398596d7c26757f0754dd1f7451cc7ef790b139ff40d6d6818853",
            "onnx::MatMul_10136_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10136_scale","3385cb722d33907dba31457e4f68e6dca8b8fb738901e12f6d04132841512da4",
            "b.encoders.3.encoder.layers.3.nonlin_attention.out_proj.bias","d6897bccec3a7a9b50a6a367ef6fb9c03fc5285fcd1d1d1393610cebd9dc454d","057f6a3e63c1356fac4ac8a689a24c1cfc8b3fc4a16ba01dbed2f79dd2b82b29"),
        2912=>Read(t,512,96,
            "onnx::MatMul_10137_quantized","8adf0fb600466ff5b80beaedc02e500e4c02557608daa7905826f6da60294a89","0287323d0dc4b5f8703ebaa6211ad03d9c2fa5882d38dca469792fa785509cc6",
            "onnx::MatMul_10137_zero_point","2ea9ab9198d1638007400cd2c3bef1cc745b864b76011a0e1bc52180ac6452d4",
            "onnx::MatMul_10137_scale","d4391fd3fc7b0e7da39e07d15a9540e4ad9a96cda9c139e2d5b4d6edc309b369",
            "b.encoders.3.encoder.layers.3.self_attn1.in_proj.bias","9372eae246852c419491e83e1f23f03f29db5cfd82d51656083601604bef9c6e","830200b7c27c7daff11fdba7cf5df5169ba5aff47e66395111b6533b00a777e9"),
        2933=>Read(t,96,512,
            "onnx::MatMul_10139_quantized","49c9672d495000bd2fce1c7499367792b8a6c21b3808aa35ceda61c6931aff7c","b8692843538977867a54ce87fd5819d56529c4b829a9d3498da4d47b81871a5b",
            "onnx::MatMul_10139_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10139_scale","23bfeffd178c5ef72658b8b4a5b5541eaa9e9c4105962d411197619240f6638d",
            "b.encoders.3.encoder.layers.3.self_attn1.out_proj.bias","246323b13cde186d073df5ea6940e182527562b1ee91a4ecfea8dc32d3412e37","511008983c9bdd027f7aae6be689e988aef3d06f13cb4116093521bd62083d15"),
        2936=>Read(t,512,1024,
            "onnx::MatMul_10140_quantized","4a04f24411d282cf58ff5f75056cdd88ea11f944f2c3e12ea0d421f9d3622f14","8360e823657c2180f0b858cf2c40a4d1c4e7415f26f75955063c7c8e9ea646e5",
            "onnx::MatMul_10140_zero_point","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef",
            "onnx::MatMul_10140_scale","94dbcb72e7897ad8f24c7d4f1f5961fcaf609e052cf75d19f10e04e53d337873",
            "b.encoders.3.encoder.layers.3.conv_module1.in_proj.bias","9c2d59bbc7863c17680e31df2292181a9d6d9b5f24fe3beb0471c7183f8c1a9d","ddb45914ba84ce517871a59d9ffc4acce284a9664f22ae4edb9e19ce68a2911e"),
        2963=>Read(t,512,512,
            "onnx::MatMul_10141_quantized","99be494dc5a421703594b54ea2661a702de1866ea846deff2909de29ec0743b5","5b3b322d8403c79962c9c001391994706baf5a38cbc0a1625e07d5b001d898bf",
            "onnx::MatMul_10141_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10141_scale","260a8606ba7432d6a53543dc5d62f7395d84f6951e687ebba272ab1bbcd16b83",
            "b.encoders.3.encoder.layers.3.conv_module1.out_proj.bias","a0a973fbc74a556d1246d051c4c163349e173632692ad590b5bf34a070bb5921","bdd514fbd090d62634f340884beaa653284b0ecfd4de32c165dd932e4b1a15c7"),
        2966=>Read(t,512,1536,
            "onnx::MatMul_10142_quantized","811d77dd8d12e1b9e6c1802ed2a2c9b603db15a0e9abe6c7227c870296795a42","7e65afd9e892817ae66238c7cb43d926ca2c856a6c533ba610d343a36658d4ca",
            "onnx::MatMul_10142_zero_point","80422bc3d307b4a25bdafcc84ac7fb01cb55a09810e8b0f37bb12e0edb5c48ca",
            "onnx::MatMul_10142_scale","efe3dcbdda50a28a8f6fbdd0ef234bf1333481cb127fc3b35ec600321df62883",
            "b.encoders.3.encoder.layers.3.feed_forward2.in_proj.bias","dbb870dfbf5727e565ff341ccdbe628bca68bd320ac7337c70936689523b6c6f","bebb622ff633087dd5a9bb6f6197ac2e9625c0b3967f65ae15d53dc1d09dea36"),
        2977=>Read(t,1536,512,
            "onnx::MatMul_10143_quantized","81a7049b383e48bf187f5611eba2f4b6599591d3a2d6d2c421c744d7cdb13224","da3a3d356a8b8739de9444879a0544cb9788533c43629ad6fc08831d78384b6d",
            "onnx::MatMul_10143_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10143_scale","17b10132d9501cb7c3c21abb3d698147cecf920fb9d1041310954972447949a0",
            "b.encoders.3.encoder.layers.3.feed_forward2.out_proj.bias","5b6bfd27a43eddb065ac2f70c4703f8bb64bf64d4c95b5620864818ad79252d5","e9ac8da7f0f159f3817edf3ad767473e8291f97c1ac851f50b85cfc3d9f70a0b"),
        2983=>Read(t,512,96,
            "onnx::MatMul_10144_quantized","0f302d51da96aa519ed22ebaedea6c739a55f139e150740b0e5413780f5a662e","540fdc8d9df7c1a6557e179333d5a1edbfd7185eb41aa5257cf98d149f48baac",
            "onnx::MatMul_10144_zero_point","2ea9ab9198d1638007400cd2c3bef1cc745b864b76011a0e1bc52180ac6452d4",
            "onnx::MatMul_10144_scale","d338a65baab51f0e2486dff46aa2e36ea6b740a59cbb3577b97b415aad47b64f",
            "b.encoders.3.encoder.layers.3.self_attn2.in_proj.bias","2ea54b8ebc9d59562b3d7a6937a86b7380edbc5ba32bfa462350c35f991351d8","ab9bf917789cd795b4b1102f9983764d0cbbf98eb1f21f3ae2b6d2ad7bbd0813"),
        3001=>Read(t,96,512,
            "onnx::MatMul_10146_quantized","f559698ff0383f19593cd781bf9f0ed8ebb8947e6aa148e2f6d95eea77243a1f","fb8bfcbf3faacc32a7e4cc5d93b0a137e86131073153c5249d828327c2cd9c07",
            "onnx::MatMul_10146_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10146_scale","666ef4ee638f1fa6242d0a7d7ef9f01a09a994e5c5ab0ed2cd5e43423956e42d",
            "b.encoders.3.encoder.layers.3.self_attn2.out_proj.bias","f6307696786c0b110fa637747385633c02ee827da191599bc20964db71e7a5c7","0e107e7b7085c2ca27e59cb278e574af1ffb4e953275a3c77eb40958ab35f05c"),
        3004=>Read(t,512,1024,
            "onnx::MatMul_10147_quantized","3201ad4403eccbb4260ae79cc92533b85cbb4e670fdf1f89af61e22929eec43d","9a30b943f9ff1541176859428dcb8542a13c6a9c906347a17df573b411cd4441",
            "onnx::MatMul_10147_zero_point","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef",
            "onnx::MatMul_10147_scale","b7f06e9110f38be4f5c273aa52b95a298cd0f26a07a5b197356eabe9b21da975",
            "b.encoders.3.encoder.layers.3.conv_module2.in_proj.bias","f21a9774aeca684442eda851d284818fcb0421b67f9e6e0b176a52677c1cf528","6eaa340460c54c6ca3c7d9409aa02f729140878a6997cc395e1df695e368b8a3"),
        3031=>Read(t,512,512,
            "onnx::MatMul_10148_quantized","684da17aa968737e5e58678650732f39919f8ac47568b870cc3e553c847c59a5","1a04ecdcf7463b2bfd4b87e3fb602546da942b54d8aaad33b93bedeeb8bded57",
            "onnx::MatMul_10148_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10148_scale","d21c4da4118761e0c13a5115b043a0193ce846d24e53d126187ac7e30d311b18",
            "b.encoders.3.encoder.layers.3.conv_module2.out_proj.bias","86d4846800a322653baa88eb88ad73b41f828a02239da07adba58b36d60c9d02","9818b6c377f628fd112b0bbc4bc3469fdceac673fbc99ee952ce578cc48cfd2c"),
        3034=>Read(t,512,1920,
            "onnx::MatMul_10149_quantized","08e19b692cf0956330bfebe413801ed6a828499673ecdef3fc6f17f81624b309","d4295cde02027e6b4ee58b8cb8fe63277677fb80ddfd91ca4711a30d2681b159",
            "onnx::MatMul_10149_zero_point","155e437b946ac82ae591ff382b8d19efda9397b2282672dbabd91ec31ce8a651",
            "onnx::MatMul_10149_scale","98b9d755e1ba5582db11845e75e75c428cf14faa544fe9738df33c4c5b10a4e2",
            "b.encoders.3.encoder.layers.3.feed_forward3.in_proj.bias","b9ce34a8ab7cb209ef200804c051bba56715b61237a199ae58b9bf8589d8e6e5","62f7aed494e2713b0796d961cd258bb257d213312ef28a81f2091b53dfa0f8e1"),
        3045=>Read(t,1920,512,
            "onnx::MatMul_10150_quantized","3714f2911ed6806c2ba0a9eaebe5418e007fb97e5fbda2f17af7cdf81d058131","72eae8bd447216c8424b882e25bd6144ffd043a37fbe861c557679e6f9363c8d",
            "onnx::MatMul_10150_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_10150_scale","a09aaf17bfc36755d09496b7ad051187c821493b825a753d5b5f598df455be31",
            "b.encoders.3.encoder.layers.3.feed_forward3.out_proj.bias","7023861b3bc4ef9f2acbed03581691731ab549527364b6511d71193f9d9b7681","1b1f78818397a8724eaf54398b1478463da17940882c9104418bcd42f19f25c4"),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    private static float[] Mid10(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.3.bypass_mid.bypass_scale","d1c2c1833d70538a3ea471c310a477b8e0e280c4fa1097c1afe546f4cc70c170",512);
    private static float[] NormBias10(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.3.norm.bias","713f4002ef1c893383b8f66311060786f968bcc75c843fc534c2349f71701ac7",512);
    private static float NormScale10(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"/b/3/encoder/3/norm/Exp_output_0","91cc6602c1908f8aa96c677ddabd504f8b2331beb2dccbdd56fcddbff0556fe6")[0];
    private static float[] TerminalBypass10(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.3.bypass.bypass_scale","26e7719ef310e6b0f6fbe216fce0dd2d0beb27e7c137bb7476b43ed1f942dfe9",512);
    private static float[] DepthW10(PeelPinnedModelTensors t,int node)=>node switch
    {
        2952=>PeelDirectTensorLayouts.Depthwise(t,"b.encoders.3.encoder.layers.3.conv_module1.depthwise_conv.weight",512,15,"6f2cbaa429d6921f330544c662b7e94b81eb79882feb0bb2e71d5dcc98993c17","6e4c2874f1aa58bef5ed5e3c8ea58060def3f32a8fbf382eb8973c10a0b56dec"),
        3020=>PeelDirectTensorLayouts.Depthwise(t,"b.encoders.3.encoder.layers.3.conv_module2.depthwise_conv.weight",512,15,"7f267295dcc52bc6bbf10018b0f589fecbb163ef9c5aadb7653500598bb7dead","ca9aeb731e9cef04eaeb66e27db77d92543384fa61bafe1252901ed0779e5dc5"),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    private static float[] DepthB10(PeelPinnedModelTensors t,int node)=>node switch
    {
        2952=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.3.conv_module1.depthwise_conv.bias","0a30c9c39a1f73b6e568b87bb07d4434652046ae8af2903d9a42a5b6ee6d8b95",512),
        3020=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.3.conv_module2.depthwise_conv.bias","bf9de999e1bab616a7b7ee617c742925c14eb1f367925b7f4beb84df7b649b30",512),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
}
