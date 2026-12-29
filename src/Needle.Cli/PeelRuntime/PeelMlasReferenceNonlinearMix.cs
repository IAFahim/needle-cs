using System;

namespace Needle.Experimental.Peel;

internal static class PeelMlasReferenceNonlinearMix
{
    internal static void Compute(ReadOnlySpan<float> gated,ReadOnlySpan<float> postgate,ReadOnlySpan<float> prob,
        int time,int batch,Span<float> post,Span<float> mix=default,int valueWidth=PeelNonlinearAttention.V)
    {
        if(valueWidth!=144&&valueWidth!=192&&valueWidth!=288&&valueWidth!=384)throw new ArgumentOutOfRangeException(nameof(valueWidth));
        int V=valueWidth;
        if(time<1||time>3000||batch<1)throw new ArgumentOutOfRangeException(nameof(time));
        int rows=checked(time*batch),n=checked(rows*V),pn=checked(checked(checked((valueWidth==384?8:4)*batch)*time)*time);
        if(gated.Length!=n||postgate.Length!=n||post.Length!=n||prob.Length!=pn||(!mix.IsEmpty&&mix.Length!=n)||
           gated.Overlaps(post)||prob.Overlaps(post)||(postgate.Overlaps(post,out int off)&&off!=0)||
           gated.Overlaps(mix)||postgate.Overlaps(mix)||prob.Overlaps(mix)||post.Overlaps(mix))
            throw new ArgumentException("Reference nonlin mix shape/alias.");
        foreach(float v in prob)if(!float.IsFinite(v)||v<0f||v>1f)throw new ArgumentException("Invalid probability.");
        foreach(float v in gated)if(!float.IsFinite(v))throw new ArgumentException("Invalid gated value.");
        foreach(float v in postgate)if(!float.IsFinite(v))throw new ArgumentException("Invalid postgate.");
        for(int q=0;q<time;q++)for(int b=0;b<batch;b++)
        {
            int po=(b*time+q)*time,at=(q*batch+b)*V;
            for(int j=0;j<V;j++)
            {
                float s;
                if(time==1)
                {
                    s=prob[po]*gated[b*V+j]+0f;
                }
                else
                {
                    s=0f;
                    for(int start=0;start<time;start+=128)
                    {
                        int stop=Math.Min(time,start+128);float acc=0f;
                        for(int k=start;k<stop;k++)
                            acc=MathF.FusedMultiplyAdd(prob[po+k],gated[(k*batch+b)*V+j],acc);
                        s=start==0?acc:MathF.FusedMultiplyAdd(acc,1f,s);
                    }
                }
                if(!mix.IsEmpty)mix[at+j]=s;
                post[at+j]=s*postgate[at+j];
            }
        }
    }

    internal static (PeelNonlinearAttention.Quantization Input,PeelNonlinearAttention.Quantization Output)
        Run(PeelNonlinearAttention model,ReadOnlySpan<float>x,ReadOnlySpan<float>prob,int t,int b,
        Span<float> workspace,Span<float> output,PeelNonlinearAttention.Diagnostics? d=null)
    {
        ArgumentNullException.ThrowIfNull(model);
        if(t<1||t>3000||b<1)throw new ArgumentOutOfRangeException(nameof(t));
        int rows=checked(t*b);int nv=checked(rows*model.ValueWidth),nc=checked(rows*model.Width);
        if(x.Length!=nc||output.Length!=nc||workspace.Length!=checked(2*nv)||prob.Length!=checked(checked(checked(model.HeadCount*b)*t)*t)||
           x.Overlaps(output)||x.Overlaps(workspace)||prob.Overlaps(output)||prob.Overlaps(workspace)||workspace.Overlaps(output)||
           (d!=null&&(d.Rows!=rows||d.Width!=model.Width||d.Aliases(x)||d.Aliases(prob)||d.Aliases(workspace)||d.Aliases(output))))
            throw new ArgumentException("Reference nonlin composition shape/alias.");
        foreach(float v in prob)if(!float.IsFinite(v)||v<0f||v>1f)throw new ArgumentException("Invalid probability.");
        const PeelAttentionDotProfile profile=PeelAttentionDotProfile.LegacySaturatingPairs;
        var gated=workspace.Slice(0,nv);var pg=workspace.Slice(nv,nv);
        var a=model.Prepare(x,rows,gated,pg,profile,d);
        Compute(gated,pg,prob,t,b,pg,d==null?default:d.Mix,model.ValueWidth);
        if(d!=null)pg.CopyTo(d.Post);
        var z=model.Output(x,pg,rows,output,profile,d==null?default:d.Q2,d==null?default:d.OutRaw,d==null?default:d.OutBias);
        return(a,z);
    }
}
