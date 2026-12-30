using System;
using System.Runtime.InteropServices;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelDepthwise
{
    private float Product(ReadOnlySpan<float> x,ReadOnlySpan<byte> invalid,int t,int b,int time,int batch,int ch,int k)
    {
        int src=time+k-Radius;
        float v=src>=0&&src<t&&invalid[batch*t+src]==0?x[(src*b+batch)*Channels+ch]:0f;
        return v*weight[k*Channels+ch];
    }
    internal void RunReferenceBatch(ReadOnlySpan<float> x,ReadOnlySpan<byte> invalid,int t,int b,Span<float> y)
    {
        if(!((((Channels==192&&(Node==322||Node==254||Node==507||Node==575))||(Channels==256&&(Node==802||Node==870||Node==1055||Node==1123||Node==4064||Node==4132||Node==4317||Node==4385)))&&Kernel==31)||(Channels==384&&(Node==1371||Node==1439||Node==1624||Node==1692||Node==1877||Node==1945||Node==3255||Node==3323||Node==3508||Node==3576||Node==3761||Node==3829)&&Kernel==15)||(Channels==512&&(Node==2193||Node==2261||Node==2446||Node==2514||Node==2699||Node==2767||Node==2952||Node==3020)&&Kernel==15))||t<1||b<1||checked(t*b)>MaxRows||invalid.Length!=t*b||x.Length!=checked(t*b*Channels)||y.Length!=x.Length||x.Overlaps(y)||invalid.Overlaps(MemoryMarshal.AsBytes(y)))
            throw new ArgumentException("Reference depth shape/node/alias.");
        for(int batch=0;batch<b;batch++)for(int time=0;time<t;time++)
        {
            byte m=invalid[batch*t+time];if(m>1)throw new ArgumentException("Reference depth binary mask.");
            if(m!=0)continue;
            int i=(time*b+batch)*Channels;
            for(int ch=0;ch<Channels;ch++)if(!float.IsFinite(x[i+ch]))throw new ArgumentException("Reference depth finite input.");
        }
        for(int time=0;time<t;time++)for(int batch=0;batch<b;batch++)for(int ch=0;ch<Channels;ch++)
        {
            float sum=0f;int k=0;
            for(;k+4<=Kernel;k+=4)
            {
                float g=Product(x,invalid,t,b,time,batch,ch,k);
                g+=Product(x,invalid,t,b,time,batch,ch,k+1);
                g+=Product(x,invalid,t,b,time,batch,ch,k+2);
                g+=Product(x,invalid,t,b,time,batch,ch,k+3);sum=g+sum;
            }
            if(k+2<=Kernel)
            {float g=Product(x,invalid,t,b,time,batch,ch,k)+Product(x,invalid,t,b,time,batch,ch,k+1);sum=g+sum;k+=2;}
            if(k<Kernel)sum=Product(x,invalid,t,b,time,batch,ch,k)+sum;
            y[(time*b+batch)*Channels+ch]=sum+bias[ch];
        }
    }
}
