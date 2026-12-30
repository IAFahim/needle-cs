using System;
using System.IO;
using System.Runtime.InteropServices;

namespace Needle.Experimental.Peel;

internal static class PeelStage3Block7PinnedData
{
    internal readonly record struct Affine(int In,int Out,sbyte[] W,float[] S,float[]? B,string SumSha)
    {
        internal float[] Bias=>B??throw new InvalidDataException("Missing authenticated affine bias.");
    }
    private static Affine Read(PeelPinnedModelTensors t,int input,int output,string w,string rawW,string normW,
        string z,string rawZ,string s,string rawS,string? b,string? rawB,string sum)
    {
        _=PeelDirectTensorLayouts.Require(t,z,PeelTensorType.Int8,rawZ,output);
        var weights=PeelDirectTensorLayouts.Matrix(t,w,z,input,output,rawW,normW);
        var scale=PeelDirectTensorLayouts.Floats(t,s,rawS,output);
        var bias=b is null?null:PeelDirectTensorLayouts.Floats(t,b,rawB??throw new InvalidDataException("Bias identity absent."),output);
        return new(input,output,weights,scale,bias,sum);
    }
    internal static void VerifySums(ReadOnlySpan<int> sums,Affine p)
    {
        if(sums.Length!=p.Out)throw new InvalidDataException("Derived affine sum shape.");
        PeelDirectTensorLayouts.Verify(MemoryMarshal.AsBytes(sums),p.SumSha,"Stage3 weight sums");
    }
    internal static Affine Load(PeelPinnedModelTensors t,int node)=>node switch
    {
        2033=>Read(t,512,1152,
            "onnx::MatMul_9973_quantized","9cbc642728aeeb436447876dec00a4f58b2ba11306975e90b3f51dce0a448d0b","6c617ba34ed982aa628c1248d980e64d08a3febcd5cd30c2638fa07f2e9cec41",
            "onnx::MatMul_9973_zero_point","4cf9816ed1062189ff0c8d427fba5e912cc68fc9af76cf7f08fd255977de3b33",
            "onnx::MatMul_9973_scale","cfba335ee4993f9b7ac623133f192c0c3ee7fd90d501e367e16a42dafab56733",
            "b.encoders.3.encoder.layers.0.feed_forward1.in_proj.bias","9045bda5078fefe2fa832111e3a5d4d013b74e70539c4142fbe1db486b58bcfe","c565e51a6979b26af2d242482dc29d540d30bb7c56ce42c997201be387e10a6f"),
        2044=>Read(t,1152,512,
            "onnx::MatMul_9974_quantized","bcab2a76011a857c038bb7f3aeebee1246719302f95ffb4a2b4b5655db8351ef","a7e2a7a3c0baa8e5e990d9fe763ab73d63621e38a9a49d93def07afec4b8014a",
            "onnx::MatMul_9974_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_9974_scale","5ef05a18a84e6b69c613a73ae65617fffaa6b137f7ff01a932c2389e2383195d",
            "b.encoders.3.encoder.layers.0.feed_forward1.out_proj.bias","302333f7f213fb66b38a5c921e423f36fcdabbbc8c10a81d75c66fa8dfc61174","7814ace0851a9118c4614e9310b8290f03e646c8a298feadfadf4dfdcd34f9e2"),
        2047=>Read(t,512,1152,
            "onnx::MatMul_9979_quantized","a657e605e8cc9632e474339149919be551a54aed5c75476be327accc3bf02c5b","354e41475d42ae36ac144e227ed362d60652b3755d8301b7dead7dc1ee49293b",
            "onnx::MatMul_9979_zero_point","4cf9816ed1062189ff0c8d427fba5e912cc68fc9af76cf7f08fd255977de3b33",
            "onnx::MatMul_9979_scale","cfa49f0a98c679444bc2768d09cc23316c9c6d0abb8d1feaac66275257bdbb4a",
            "b.encoders.3.encoder.layers.0.nonlin_attention.in_proj.bias","5a36306ba9c0e147c4eb80d16f71beb03cdc182a2bd3194ddebc878775046622","b2566a23f651879c8f4b9ad0330ebe9c485068ff37ad5a34338add587938f2aa"),
        2080=>Read(t,48,32,
            "onnx::MatMul_9966_quantized","4798d15ed453f6452f2ea3faa9098015bae0b0056866dbf53cabf1610f965877","921c495f3d199e1545fb94179470d03aacbb232221b0527f5aa843610ee10b0a",
            "onnx::MatMul_9966_zero_point","66687aadf862bd776c8fc18b8e9f8e20089714856ee233b3902a591d0d5f2925",
            "onnx::MatMul_9966_scale","3b74f3f137bf7e0a09c372ff874c9a7ed501a0d66b45a9ac673fcb5f4ffbc750",
            null,null,"5ebf5a407191407b68698e510ff97c3e47cb00daa0888760fe9906742ae7b1a1"),
        2081=>Read(t,512,544,
            "onnx::MatMul_9947_quantized","9dd52d012955ace68e29aa8bca4d4ccf5d96338a4505419276a43f4e47dc18da","1ff70a7ef1abbabd683ee089ca8134c30d95f16db3ae26c1830bbc4d23b424d2",
            "onnx::MatMul_9947_zero_point","44ddd2f478477ebd1c1cd5b99400af48cd46033c59173195f48870e608cec810",
            "onnx::MatMul_9947_scale","37b9c0ae9caa47109854ed6c88e5a5169bb06b6868924bf69af0ed8faba5d334",
            "b.encoders.3.encoder.layers.0.self_attn_weights.in_proj.bias","d4f8a41965cd2cdd704780114d26af63de2749190b679489db0ef0e5ab16ce78","409d60d791d1e1da6546dddc2fcb6d0c979c58f465574386eae60d1b9942e6d7"),
        2150=>Read(t,384,512,
            "onnx::MatMul_9983_quantized","55c90448e3dcfb88ba9d79f636350f5ec63a965e4e5de10c85dd88cd73aea3a9","a923920dba0afa488e12abda9c79734389111aa5c13cce7935aef215184dd24b",
            "onnx::MatMul_9983_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_9983_scale","fcbd8ec678147671370f7b10e135e89965be3d326594b2345f211759727115e7",
            "b.encoders.3.encoder.layers.0.nonlin_attention.out_proj.bias","8e0a91f13cfd008fa29419dc44402bb325ceeea2f573cbf239a83ae60648cc70","4f27546d2cf7a08f3ed0a85dfbca874b659825f7ecbb577335c816aedaf27f2a"),
        2153=>Read(t,512,96,
            "onnx::MatMul_9984_quantized","68efa0cb4c5cb1f86ee29a858836c70d508a00e2419d422568a5804406584486","360948a8eb8b8ba4d54ba29da6cbf2ecdfe7eea0d61885914c64675b736c833c",
            "onnx::MatMul_9984_zero_point","2ea9ab9198d1638007400cd2c3bef1cc745b864b76011a0e1bc52180ac6452d4",
            "onnx::MatMul_9984_scale","b1c5ecc3fd3f50529452a5ca18f70bc913deb73c8b461eb783e1cdeb98ed4270",
            "b.encoders.3.encoder.layers.0.self_attn1.in_proj.bias","2c8545c12125fc741f269b8606c705fa29f815da2d33c98d73e6e1d6bf1b8477","2c54aeef9c92a3819a943d843c8e8c8d3b936b856d0b317ca2c2b8f416390b2d"),
        2174=>Read(t,96,512,
            "onnx::MatMul_9986_quantized","1b597316b20741c5a539737031a74446fe2defae667634d853c50525e262c6b1","cea9a9330a2f078b8e36ba696e632998811f70d589237064f77431ec4804886e",
            "onnx::MatMul_9986_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_9986_scale","10de227c1eac04c0203b3a96fe63716fb39f8a4239c451cf13afd9ab4cc7b77c",
            "b.encoders.3.encoder.layers.0.self_attn1.out_proj.bias","1af09abd25d1474822d2d2e9f85da87ebf6bb6060e13d507d89e442feb79790c","4d8cabade46259d920b5081782995f736f83ce3fad0ac7380d568ea7652b638d"),
        2177=>Read(t,512,1024,
            "onnx::MatMul_9987_quantized","59c87485c2bf32f4fa98b73f884633b5244b0cf9461d245559637a0469a310e3","9ddc4c3db42dbabf93a8e66e86fa42e24861dbd876ec0c9c6bb9dde8853be1c5",
            "onnx::MatMul_9987_zero_point","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef",
            "onnx::MatMul_9987_scale","3265210f01d75127d523a79daf8daab80bfd227aaea2e2a4441359bb0c4ba888",
            "b.encoders.3.encoder.layers.0.conv_module1.in_proj.bias","46aeafcd6b4305d883587dd12519a6684120dd250594780e76abfb4ff9c27b2a","efe30a8dc36fff5c87c392cc49d183a5917e6737fe300e74190386efef4d7a5c"),
        2204=>Read(t,512,512,
            "onnx::MatMul_9988_quantized","fb877993d5127b3bed5f0a2e2876ba300fde6250870e76e3fa23774601c46897","0672811e27484545c3550a84ff7e32b0aabd2efea8e9422ce8e1afee91c0c0ea",
            "onnx::MatMul_9988_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_9988_scale","61b2b53c96bd98a9d3107eaad93238855841e75dab3a893abe694a1ac7c63d68",
            "b.encoders.3.encoder.layers.0.conv_module1.out_proj.bias","6d4c70ac0bfda1770cebc59b0b721abeb9bd1f9f05ec37a61bd9b1ffc1fcd761","22004bc97ef4eace2fc4ce0c998034db6de60fc41e2ca49fee5a13fdeff22283"),
        2207=>Read(t,512,1536,
            "onnx::MatMul_9989_quantized","554795004282bb8c4c9f3e827b8f2065c0a9db2e9f1865d8023ee34ee16091db","9b4b45e2eec2c9c39e6af5d907b70cd3d3da24aec344d6977d566c5b995c1192",
            "onnx::MatMul_9989_zero_point","80422bc3d307b4a25bdafcc84ac7fb01cb55a09810e8b0f37bb12e0edb5c48ca",
            "onnx::MatMul_9989_scale","2a893b0f89911662a8a4d2f3bef97772f728689a8b1b78c5fd455b9051136ec0",
            "b.encoders.3.encoder.layers.0.feed_forward2.in_proj.bias","a3d01e7346d3c3d3501534c972a90decfa3d0ba5acdc0741c015dde4d4d89b47","0c605c19c5fa9f0976a1781e6bbf00b4bb11b53737ab87cbb66c478554090f5f"),
        2218=>Read(t,1536,512,
            "onnx::MatMul_9990_quantized","9135b14510b37636fcee78410e0ad1b17146d23cd8f0c67f57ea2bdec79a881a","e10fdb2519fb08bcd7753d75a1e422d35b43a7cd88ef56d84359ed8ff82d1b09",
            "onnx::MatMul_9990_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_9990_scale","57b17c53471cacb42d17c37dc541d3b0b465e1e5d697582bb967b4463cfa3d2f",
            "b.encoders.3.encoder.layers.0.feed_forward2.out_proj.bias","090f2f93406bc1cd95fc2c62d87e1abab4540d13951196377fa71fcd21592aa9","12c24722266bb39be27b66b2dc47de9fca0da73ee231c49e66d66807e844e494"),
        2224=>Read(t,512,96,
            "onnx::MatMul_9991_quantized","5532713218b2b20374615ff144be53f15e2bddb05b3d8b3cef0fe2b1c49ab94b","7a0659a53e93c4584a2087f0eabda0059ace171b473ceaa04edae3f19e4b4255",
            "onnx::MatMul_9991_zero_point","2ea9ab9198d1638007400cd2c3bef1cc745b864b76011a0e1bc52180ac6452d4",
            "onnx::MatMul_9991_scale","855f096708142da613d1225ae0b598846a1f45892d7708a3d0a97f4714025288",
            "b.encoders.3.encoder.layers.0.self_attn2.in_proj.bias","b4f951750afb8f87ac2c97725918101de352c7671bfc5e13fe03a914730e3a83","eafaf6b109ac3432094f0f4a092bad0e6b43b61799599c523613c5659ea3505b"),
        2242=>Read(t,96,512,
            "onnx::MatMul_9993_quantized","54e9444d0b6c22798699bf447e8c8601b2a78a72bfec75fdc81885caf7f9b0d7","9b1ebac6dd5349077234bfe432766341b99dad4ffa33d25f4046235c3bc26e69",
            "onnx::MatMul_9993_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_9993_scale","56669eb5132c6683dcc5570de6c57d3ab1cbcb6d4354066019a8d57de23d5bf6",
            "b.encoders.3.encoder.layers.0.self_attn2.out_proj.bias","43cfb8716c5011b901099c79de90af4ca3d5a59bfb7f8f7e04e5013fde6a4a07","38416ceb01eb21c793b18b96133e8ec27f5e8f4e4625f82aa71097ba04fad626"),
        2245=>Read(t,512,1024,
            "onnx::MatMul_9994_quantized","3b465431d30210e683ef1b0f0a414d2a6dc1fd0aa4ae50bd59e681c49e85a07d","4aaf53903f0b65f17d50c099fd7781aa038a70c4ea74f9395dc9c58af9c70fc4",
            "onnx::MatMul_9994_zero_point","5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef",
            "onnx::MatMul_9994_scale","56d210a0b7bf74237f63619e23e7c63ce3d33471f7fc700226bf7c87b7c9e0b7",
            "b.encoders.3.encoder.layers.0.conv_module2.in_proj.bias","e14f346418c283378fab57e89b47f44041423fda045e04a93192b5aa7e08965a","651f187eed7eeb00bcc620f4e1cba5cead570e20d2cc386cd8369949bf76be34"),
        2272=>Read(t,512,512,
            "onnx::MatMul_9995_quantized","bba5f34de025a0c5fa5bc19aeb1822199c138ff5331066081deee28a064b7e11","c6786444d940d01138cea7c1a9edf7a1b8c181c5cb2e65682f5a9fc5d66bb376",
            "onnx::MatMul_9995_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_9995_scale","8ea2cffdb2d6c660cd400e1e287e5f1b9a743d0cbd4840338f5b1d2d3b1fbcc5",
            "b.encoders.3.encoder.layers.0.conv_module2.out_proj.bias","e41da48637971e18373563ac65ce7df812fd64b24b6cdd1867eaaba2a6ee8716","4c7c7a44905222eeb6948934238dff9d7b3ccebcf33bf457185c29b4477f42db"),
        2275=>Read(t,512,1920,
            "onnx::MatMul_9996_quantized","0c6eb316ef7d65aa4768d4b968c46003bb76f5e9cc058a993198630be9cc6512","af5f2f62a102fe304e43c40eb54e3dd7956b93ba80721dd4e07c6fd3516a1470",
            "onnx::MatMul_9996_zero_point","155e437b946ac82ae591ff382b8d19efda9397b2282672dbabd91ec31ce8a651",
            "onnx::MatMul_9996_scale","61006ca6c05cdce8dffbcf101aa6669d567e23e071cfc7a6e41e97f81dfa74b0",
            "b.encoders.3.encoder.layers.0.feed_forward3.in_proj.bias","155372961246cd01e62f4a93b0855e3052eb4372a05b05fcc285d2843eef72e4","c3168956d1cc9d382b22dade6b364a28f3c4d88e20920c0b29e5cb5695d7ea6e"),
        2286=>Read(t,1920,512,
            "onnx::MatMul_9997_quantized","b380ea28a50420c534df9585740f02df304c0390629546b421d29725a0026a20","151964de14cdfd5f99cd6a3f3edc9a2e079899f0ac18e8051f6f49896deaf247",
            "onnx::MatMul_9997_zero_point","076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560",
            "onnx::MatMul_9997_scale","0e4cd3803bf6fcd215e3de1b4782f48e72d8805ec0992c6912cc18bb346915f3",
            "b.encoders.3.encoder.layers.0.feed_forward3.out_proj.bias","09acb29110d8eac56960a1e9386ebd0b8789d92c5a9750149aa27e9db6cd1ae4","6860b3f59f5d064dddef3163fd46dea78d3036b107ade469f2eac8955616697d"),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    internal static float[] Mid(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.0.bypass_mid.bypass_scale","b9d3f6468c8967c63a78b25f2e83b3bd5e4bb0e5f8e5458f823d8ac779459327",512);
    internal static float[] NormBias(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.0.norm.bias","04dbdb2dcd83402362e7a292597d6367b017b2ac4039aed7068b503d3bd56bce",512);
    internal static float NormScale(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"/b/3/encoder/0/norm/Exp_output_0","17b16f53fad89413c610349f8d8d2e4fc533b7274771d4030cd941db1daecbec")[0];
    internal static float[] TerminalBypass(PeelPinnedModelTensors t)=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.0.bypass.bypass_scale","961de1a4acd3940edb1cf8bfdf0a570b489ef3bef998e9e3c7fb52e9d72a1c9d",512);
    internal static float[] DepthW(PeelPinnedModelTensors t,int node)=>node switch
    {
        2193=>PeelDirectTensorLayouts.Depthwise(t,"b.encoders.3.encoder.layers.0.conv_module1.depthwise_conv.weight",512,15,"b4d5c9328292e440b8e3695b1740161c34e3f234746ab2e1f2d28081fd14f5cd","22a8c7e0c84010007adbb5370f919509e0eb64907c734fe9d8bb966a3f2beb45"),
        2261=>PeelDirectTensorLayouts.Depthwise(t,"b.encoders.3.encoder.layers.0.conv_module2.depthwise_conv.weight",512,15,"054be0f4032c257be63afa5930bba3631c7198b937dcf91ebdef8d3289b9b2c2","8bda649632d2f24e6e32642fb60bfd45d69f5ec8da3a430c6e274ad1cdd01088"),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    internal static float[] DepthB(PeelPinnedModelTensors t,int node)=>node switch
    {
        2193=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.0.conv_module1.depthwise_conv.bias","09a0e91ed5fc00ecd2969b1c9763ebf8d687f5be489af89c103bb46def03911e",512),
        2261=>PeelDirectTensorLayouts.Floats(t,"b.encoders.3.encoder.layers.0.conv_module2.depthwise_conv.bias","c1594735a02a7631e695e85720e270f57f557e5cba944949bbe94e5e33aa8ef7",512),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
}

internal sealed partial class PeelFeedForward
{
    internal static PeelFeedForward LoadStage3Pinned(PeelPinnedModelTensors t,int node)
    {
        if(node is not (2033 or 2207 or 2275))throw new ArgumentOutOfRangeException(nameof(node));
        var a=PeelStage3Block7PinnedData.Load(t,node);var b=PeelStage3Block7PinnedData.Load(t,node+11);
        if(a.In!=512||b.In!=a.Out||b.Out!=a.In)throw new InvalidDataException("Stage3 FF shape.");
        var result=new PeelFeedForward(a.In,a.Out,a.W,a.S,a.Bias,b.W,b.S,b.Bias);
        PeelStage3Block7PinnedData.VerifySums(result.sum1,a);PeelStage3Block7PinnedData.VerifySums(result.sum2,b);
        return result;
    }
}
internal sealed partial class PeelMidpointBypass
{
    internal static PeelMidpointBypass LoadStage3Pinned(PeelPinnedModelTensors t,int node)
    {
        if(node!=2221)throw new ArgumentOutOfRangeException(nameof(node));
        return new(node,512,PeelStage3Block7PinnedData.Mid(t));
    }
}
internal sealed partial class PeelBlockTerminalNorm
{
    internal static PeelBlockTerminalNorm LoadStage3Pinned(PeelPinnedModelTensors t,int node)
    {
        if(node!=2289)throw new ArgumentOutOfRangeException(nameof(node));
        return new(node,512,PeelStage3Block7PinnedData.NormBias(t),PeelStage3Block7PinnedData.NormScale(t),PeelStage3Block7PinnedData.TerminalBypass(t));
    }
}
internal sealed partial class PeelBlockFeedForwards
{
    internal static PeelBlockFeedForwards LoadStage3Pinned(PeelPinnedModelTensors t,int start)
    {
        if(start!=2032)throw new ArgumentOutOfRangeException(nameof(start));
        return new(start,PeelFeedForward.LoadStage3Pinned(t,2033),PeelFeedForward.LoadStage3Pinned(t,2207),
            PeelFeedForward.LoadStage3Pinned(t,2275),PeelMidpointBypass.LoadStage3Pinned(t,2221),PeelBlockTerminalNorm.LoadStage3Pinned(t,2289));
    }
}
internal sealed partial class PeelQueryKeyProjection
{
    internal static PeelQueryKeyProjection LoadStage3Pinned(PeelPinnedModelTensors t,int layer)
    {
        if(layer!=7)throw new ArgumentOutOfRangeException(nameof(layer));
        var a=PeelStage3Block7PinnedData.Load(t,2081);
        var result=new PeelQueryKeyProjection(512,8,a.W,a.S,a.Bias);
        PeelStage3Block7PinnedData.VerifySums(result.sum,a);return result;
    }
}
internal sealed partial class PeelCompactPositionalProjection
{
    internal static PeelCompactPositionalProjection LoadStage3Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,int layer)
    {
        if(layer!=7)throw new ArgumentOutOfRangeException(nameof(layer));
        ArgumentNullException.ThrowIfNull(bank);
        var a=PeelStage3Block7PinnedData.Load(t,2080);
        if(a.B is not null)throw new InvalidDataException("Unexpected positional bias.");
        var result=new PeelCompactPositionalProjection(bank,a.W,a.S);
        PeelStage3Block7PinnedData.VerifySums(result.sums,a);return result;
    }
}
internal sealed partial class PeelNonlinearAttention
{
    internal static PeelNonlinearAttention LoadStage3Pinned(PeelPinnedModelTensors t,int layer)
    {
        if(layer!=7)throw new ArgumentOutOfRangeException(nameof(layer));
        var a=PeelStage3Block7PinnedData.Load(t,2047);var b=PeelStage3Block7PinnedData.Load(t,2150);
        var result=new PeelNonlinearAttention(512,a.W,a.S,a.Bias,b.W,b.S,b.Bias);
        PeelStage3Block7PinnedData.VerifySums(result.isum,a);PeelStage3Block7PinnedData.VerifySums(result.osum,b);return result;
    }
}
internal sealed partial class PeelStandardAttention
{
    internal static PeelStandardAttention LoadStage3Pinned(PeelPinnedModelTensors t,int layer,int branch)
    {
        if(layer!=7||branch is not (0 or 1))throw new ArgumentOutOfRangeException(nameof(branch));
        var a=PeelStage3Block7PinnedData.Load(t,branch==0?2153:2224);var b=PeelStage3Block7PinnedData.Load(t,branch==0?2174:2242);
        var result=new PeelStandardAttention(512,a.W,a.S,a.Bias,b.W,b.S,b.Bias);
        PeelStage3Block7PinnedData.VerifySums(result.sumi,a);PeelStage3Block7PinnedData.VerifySums(result.sumo,b);return result;
    }
}
internal sealed partial class PeelConvAffine
{
    internal static PeelConvAffine LoadStage3Pinned(PeelPinnedModelTensors t,int node)
    {
        if(node is not (2177 or 2204 or 2245 or 2272))throw new ArgumentOutOfRangeException(nameof(node));
        var a=PeelStage3Block7PinnedData.Load(t,node);
        var result=new PeelConvAffine(node,a.In,a.Out,a.W,a.S,a.Bias);
        PeelStage3Block7PinnedData.VerifySums(result.weightSum,a);return result;
    }
}
internal sealed partial class PeelDepthwise
{
    internal static PeelDepthwise LoadStage3Pinned(PeelPinnedModelTensors t,int node)
    {
        if(node is not (2193 or 2261))throw new ArgumentOutOfRangeException(nameof(node));
        return new(node,512,15,PeelStage3Block7PinnedData.DepthW(t,node),PeelStage3Block7PinnedData.DepthB(t,node));
    }
}
internal sealed partial class PeelConvReferenceStage0
{
    internal static PeelConvReferenceStage0 LoadStage3Pinned(PeelPinnedModelTensors t,int layer,int branch)
    {
        if(layer!=7||branch is not (0 or 1))throw new ArgumentOutOfRangeException(nameof(branch));
        int i=branch==0?2177:2245,o=branch==0?2204:2272,d=branch==0?2193:2261,r=branch==0?2206:2274;
        return new(512,15,PeelConvAffine.LoadStage3Pinned(t,i),PeelConvAffine.LoadStage3Pinned(t,o),
            PeelDepthwise.LoadStage3Pinned(t,d),i,o,d,r);
    }
}
internal sealed partial class PeelStage0AttentionConvLayer
{
    internal static PeelStage0AttentionConvLayer LoadStage3Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,int layer)
    {
        if(layer!=7)throw new ArgumentOutOfRangeException(nameof(layer));
        return new(layer,PeelQueryKeyProjection.LoadStage3Pinned(t,layer),PeelCompactPositionalProjection.LoadStage3Pinned(t,bank,layer),
            PeelNonlinearAttention.LoadStage3Pinned(t,layer),PeelStandardAttention.LoadStage3Pinned(t,layer,0),PeelStandardAttention.LoadStage3Pinned(t,layer,1),
            PeelConvReferenceStage0.LoadStage3Pinned(t,layer,0),PeelConvReferenceStage0.LoadStage3Pinned(t,layer,1));
    }
}
