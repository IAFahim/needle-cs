using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;
using Xunit;

namespace Needle.Tests;

public sealed partial class EnglishG2PTests
{
    [Fact]
    public void SplitChunkUnpunctuatedCorePreservesMetadataAndPriorToken()
    {
        const BindingFlags flags = BindingFlags.NonPublic | BindingFlags.Static;
        var g = typeof(EnglishG2P);
        var tok = g.GetNestedType("Tok", BindingFlags.NonPublic)!;
        var listType = typeof(List<>).MakeGenericType(tok);
        var split = g.GetMethod("SplitChunk", flags)!;
        var wordTag = g.GetMethod("WordTag", flags)!;
        var leading = (string)g.GetField("LeadingPunct", flags)!.GetRawConstantValue()!;
        var trailing = (string)g.GetField("TrailingPunct", flags)!.GetRawConstantValue()!;
        object? Read(object token, string field) => tok.GetField(field)!.GetValue(token);
        void Check(string text, string ws)
        {
            if (text.Length == 0 || leading.IndexOf(text[0]) >= 0 ||
                trailing.IndexOf(text[text.Length-1]) >= 0) return;
            var list = (IList)Activator.CreateInstance(listType)!;
            split.Invoke(null,new object[]{"prior"," ",list});
            var prior = list[0]!;
            split.Invoke(null,new object[]{text,ws,list});
            Assert.Equal(2,list.Count);
            Assert.Same(prior,list[0]);
            Assert.Equal(" ",Read(prior,"Whitespace"));
            var result=list[1]!;
            Assert.Equal(text,Read(result,"Text"));
            Assert.Equal(wordTag.Invoke(null,new object[]{text}),Read(result,"Tag"));
            Assert.Equal(ws,Read(result,"Whitespace"));
            Assert.Equal(true,Read(result,"IsHead"));
            Assert.Equal(false,Read(result,"Prespace"));
            Assert.Equal("",Read(result,"NumFlags"));
            foreach (var name in new[]{"Alias","Phonemes","Stress","Currency","Rating"})
                Assert.Null(Read(result,name));
        }
        foreach (var text in new[]{"hello","NASA","é中","te-st","23","a!b","\ud83d\ude03","\ud800","\udc00"})
        { Check(text,""); Check(text," "); }
        for (int i=0;i<=char.MaxValue;i+=7)
        {
            Check(new string(new[]{(char)i,'a'})," ");
            Check(new string(new[]{'a',(char)i}),"");
        }
        var emptyList=(IList)Activator.CreateInstance(listType)!;
        split.Invoke(null,new object[]{""," ",emptyList});
        Assert.Empty(emptyList);
        split.Invoke(null,new object[]{"prior"," ",emptyList});
        split.Invoke(null,new object[]{"","",emptyList});
        Assert.Single(emptyList);
        Assert.Equal("",Read(emptyList[0]!,"Whitespace"));
    }
}
