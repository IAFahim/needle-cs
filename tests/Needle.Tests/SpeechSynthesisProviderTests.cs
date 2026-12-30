using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Reflection;
using Xunit;

namespace Needle.Tests;

public sealed class SpeechSynthesisProviderTests
{
    sealed class Backend : ISpeechBackend
    {
        internal Func<string,AudioSink,CancellationToken,int> Render = (_, sink, _) => { sink(new float[]{.25f,-.125f}); return 2; };
        internal int Calls,Disposals;
        public string EngineId=>"external";
        public string Locale=>"en-US";
        public string VoiceId=>"example";
        public int SampleRate=>24000;
        public int Synthesize(string text,AudioSink sink,CancellationToken cancellation)
        {
            if(Disposals!=0)throw new ObjectDisposedException(nameof(Backend));
            Calls++;return Render(text,sink,cancellation);
        }
        public void Dispose()=>Disposals++;
    }
    static int Stream(Backend b,AudioSink sink,CancellationToken token=default,bool finite=false)=>
        SpeechSynthesis.Stream(b,"external","en-US","example",24000," utterance ",sink,token,finite);
    static float[] Speak(Backend b,CancellationToken token=default,bool finite=false)=>
        SpeechSynthesis.Speak(b,"external","en-US","example",24000," utterance ",token,finite);

    [Fact]
    public void PinnedMesmInstallationRejectsUnconfiguredAndIncorrectLocalFiles()
    {
        foreach (string path in new[] { "", "relative/web/v5", "https://example.invalid/web/v5", Path.GetPathRoot(Path.GetTempPath())! })
            Assert.Throws<ArgumentException>(() => MesmPinnedInstallation.OpenHq(path));
        string folder = Path.Combine(Path.GetTempPath(), "needle-mesm-guard-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Path.Combine(folder, "models"));
        try
        {
            Assert.Contains("v59_hq.pdn5", Assert.Throws<FileNotFoundException>(() => MesmPinnedInstallation.OpenHq(folder)).Message);
            string file = Path.Combine(folder, MesmPinnedInstallation.ModelRelativePath);
            File.WriteAllBytes(file, new byte[] { 1, 2, 3 });
            Assert.Contains("length mismatch", Assert.Throws<InvalidDataException>(() => MesmPinnedInstallation.OpenHq(folder)).Message);
            File.WriteAllBytes(file, new byte[MesmPinnedInstallation.ModelLength]);
            Assert.Contains("SHA256 mismatch", Assert.Throws<InvalidDataException>(() => MesmPinnedInstallation.OpenHq(folder)).Message);
        }
        finally { Directory.Delete(folder, true); }
    }

    [Fact]
    public void PinnedMesmReaderReturnsOnlyTheExactAuthenticatedBytes()
    {
        string file = Path.GetTempFileName();
        try
        {
            const string abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
            File.WriteAllBytes(file, new byte[] { 97, 98, 99 });
            Assert.Equal(new byte[] { 97, 98, 99 }, MesmPinnedInstallation.ReadPinned(file, 3, abc));
            File.WriteAllBytes(file, new byte[] { 97, 98, 100 });
            Assert.Contains("SHA256 mismatch", Assert.Throws<InvalidDataException>(() => MesmPinnedInstallation.ReadPinned(file, 3, abc)).Message);
            File.WriteAllBytes(file, new byte[] { 97, 98 });
            Assert.Contains("length mismatch", Assert.Throws<InvalidDataException>(() => MesmPinnedInstallation.ReadPinned(file, 3, abc)).Message);
            File.WriteAllBytes(file, new byte[] { 97, 98, 99, 100 });
            Assert.Contains("length mismatch", Assert.Throws<InvalidDataException>(() => MesmPinnedInstallation.ReadPinned(file, 3, abc)).Message);
        }
        finally { File.Delete(file); }
    }

    [SanoExternalInstallationTests.LinuxLinkFact]
    public void UnityMesmInstallationRejectsProtectedFoldersAndLinkedParentsOrLeaves()
    {
        string root = Directory.CreateTempSubdirectory("needle-mesm-unity-path-").FullName;
        try
        {
            string project = Path.Combine(root, "project");
            string assets = Path.Combine(project, "Assets");
            string packages = Path.Combine(project, "Packages");
            string insideAssets = Path.Combine(assets, "StreamingAssets", "mesm");
            string insidePackages = Path.Combine(packages, "mesm");
            string sibling = Path.Combine(project, "Assets-more");
            string external = Path.Combine(root, "external");
            foreach (string directory in new[] { insideAssets, insidePackages, sibling, external })
            {
                Directory.CreateDirectory(Path.Combine(directory, "models"));
                Directory.CreateDirectory(Path.Combine(directory, "frontend"));
            }
            Assert.Equal(external, MesmPinnedInstallation.ValidateUnityHqDirectory(external, assets));
            Assert.Equal(sibling, MesmPinnedInstallation.ValidateUnityHqDirectory(sibling, assets));
            Assert.Equal(external, MesmPinnedInstallation.ValidateUnityHqDirectory(external + "/", assets + "/"));
            foreach (string path in new[] { assets, packages, insideAssets, insidePackages })
                Assert.Contains("inside Unity Assets or Packages", Assert.Throws<ArgumentException>(() => MesmPinnedInstallation.OpenUnityHq(path, assets)).Message);
            foreach (string path in new[] { "relative", Path.Combine(external, "..", "external"), Path.Combine(external, "."), Path.GetPathRoot(root)! })
                Assert.Throws<ArgumentException>(() => MesmPinnedInstallation.ValidateUnityHqDirectory(path, assets));
            string alias = Path.Combine(root, "install-alias");
            Directory.CreateSymbolicLink(alias, insideAssets);
            Assert.Contains("reparse point", Assert.Throws<ArgumentException>(() => MesmPinnedInstallation.OpenUnityHq(alias, assets)).Message);
            string projectAlias = Path.Combine(root, "project-alias");
            Directory.CreateSymbolicLink(projectAlias, project);
            Assert.Contains("reparse point", Assert.Throws<ArgumentException>(() => MesmPinnedInstallation.ValidateUnityHqDirectory(external, Path.Combine(projectAlias, "Assets"))).Message);
            foreach (string parent in new[] { "models", "frontend" })
            {
                string directory = Path.Combine(external, parent);
                Directory.Delete(directory);
                Directory.CreateSymbolicLink(directory, Path.Combine(insidePackages, parent));
                Assert.Contains("reparse point", Assert.Throws<ArgumentException>(() => MesmPinnedInstallation.OpenUnityHq(external, assets)).Message);
                File.Delete(directory);
                Directory.CreateSymbolicLink(directory, Path.Combine(root, "missing-parent"));
                Assert.Contains("reparse point", Assert.Throws<ArgumentException>(() => MesmPinnedInstallation.ValidateUnityHqDirectory(external, assets)).Message);
                File.Delete(directory);
                Directory.CreateDirectory(directory);
            }
            foreach (string relative in new[] { MesmPinnedInstallation.ModelRelativePath, MesmPinnedInstallation.LexiconRelativePath })
            {
                string target = Path.Combine(insideAssets, relative);
                string file = Path.Combine(external, relative);
                File.WriteAllText(target, "neutral");
                File.CreateSymbolicLink(file, target);
                Assert.Contains("reparse point", Assert.Throws<ArgumentException>(() => MesmPinnedInstallation.OpenUnityHq(external, assets)).Message);
                File.Delete(target);
                Assert.Contains("reparse point", Assert.Throws<ArgumentException>(() => MesmPinnedInstallation.ValidateUnityHqDirectory(external, assets)).Message);
                File.Delete(file);
                File.WriteAllText(file, "ordinary");
                Assert.Equal(external, MesmPinnedInstallation.ValidateUnityHqDirectory(external, assets));
                File.Delete(file);
            }
            Directory.Delete(packages, true);
            Directory.CreateSymbolicLink(packages, external);
            Assert.Contains("reparse point", Assert.Throws<ArgumentException>(() => MesmPinnedInstallation.ValidateUnityHqDirectory(external, assets)).Message);
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [Fact]
    public void StreamsExactChunksAndOwnsCollectedSamplesButNotBackend()
    {
        using var b=new Backend();float[] reusable=new float[2];
        b.Render=(text,sink,token)=>{
            Assert.Equal(" utterance ",text);Assert.False(token.IsCancellationRequested);
            reusable[0]=.5f;reusable[1]=-.25f;sink(reusable);reusable[0]=-.75f;sink(reusable.AsSpan(0,1));reusable[0]=0;return 3;};
        var observed=new List<float>();var sizes=new List<int>();
        Assert.Equal(3,Stream(b,x=>{sizes.Add(x.Length);foreach(float f in x)observed.Add(f);}));
        Assert.Equal(new[]{2,1},sizes);Assert.Equal(new[]{.5f,-.25f,-.75f},observed);
        var pcm=Speak(b);Assert.Equal(observed,pcm);reusable[0]=1;Assert.Equal(.5f,pcm[0]);
        Assert.Equal(2,b.Calls);Assert.Equal(0,b.Disposals);
    }
    [Fact]
    public void RejectsSelectionRateAndPreCancellationBeforeProviderInvocation()
    {
        using var b=new Backend();AudioSink sink=_=>throw new InvalidOperationException("unexpected callback");
        foreach(var (engine,locale,voice,rate) in new[]{("External","en-US","example",24000),("external","en_us","example",24000),("external","en-US","Example",24000),("external","en-US","example",22050)})
            Assert.Throws<ArgumentException>(()=>SpeechSynthesis.Stream(b,engine,locale,voice,rate,"hello",sink));
        Assert.Throws<ArgumentOutOfRangeException>(()=>SpeechSynthesis.Stream(b,"external","en-US","example",0,"hello",sink));
        Assert.Throws<ArgumentException>(()=>SpeechSynthesis.Stream(b,"external","en-US","example",24000," ",sink));
        using var cts=new CancellationTokenSource();cts.Cancel();
        Assert.Throws<OperationCanceledException>(()=>Stream(b,sink,cts.Token));Assert.Equal(0,b.Calls);Assert.Equal(0,b.Disposals);
    }
    [Fact]
    public void ValidatesBlockAndCountAndFinitePolicyIsExplicit()
    {
        using var b=new Backend();int calls=0;
        b.Render=(_,sink,_)=>{sink(new[]{float.NaN});return 1;};
        Assert.Equal(1,Stream(b,x=>{Assert.True(float.IsNaN(x[0]));calls++;}));
        Assert.Throws<InvalidOperationException>(()=>Stream(b,_=>calls++,finite:true));Assert.Equal(1,calls);
        b.Render=(_,sink,_)=>{sink(ReadOnlySpan<float>.Empty);return 0;};
        Assert.Throws<InvalidOperationException>(()=>Stream(b,_=>calls++));Assert.Equal(1,calls);
        b.Render=(_,sink,_)=>{sink(new[]{1f});return 2;};
        Assert.Throws<InvalidOperationException>(()=>Stream(b,_=>calls++));Assert.Equal(2,calls);
        b.Render=(_,_,_)=>0;Assert.Throws<InvalidOperationException>(()=>Speak(b));
        Assert.Equal(0,b.Disposals);
    }
    [Fact]
    public void CancellationAndConsumerExceptionPropagateAndBackendRemainsCallerOwned()
    {
        var b=new Backend();using var cts=new CancellationTokenSource();int callbacks=0;
        b.Render=(_,sink,token)=>{Assert.Equal(cts.Token,token);sink(new[]{.25f});sink(new[]{.5f});return 2;};
        Assert.Throws<OperationCanceledException>(()=>Stream(b,_=>{callbacks++;cts.Cancel();},cts.Token));Assert.Equal(1,callbacks);
        var marker=new InvalidOperationException("marker");b.Render=(_,sink,_)=>{sink(new[]{.25f});return 1;};
        Assert.Same(marker,Assert.Throws<InvalidOperationException>(()=>Stream(b,_=>throw marker)));
        Assert.Equal(0,b.Disposals);b.Dispose();Assert.Equal(1,b.Disposals);
        Assert.Throws<ObjectDisposedException>(()=>Speak(b));
    }
    [Fact]
    public void SwallowedCallbackFailuresRetainFirstFailureAndRejectSelfReentry()
    {
        using var b=new Backend();Exception? first=null;
        b.Render=(_,sink,_)=>{try{sink(ReadOnlySpan<float>.Empty);}catch(Exception e){first=e;}return 1;};
        var empty=Assert.Throws<InvalidOperationException>(()=>Stream(b,_=>{}));Assert.Same(first,empty);
        var marker=new InvalidOperationException("consumer marker");
        b.Render=(_,sink,_)=>{try{sink(new[]{.25f});}catch(InvalidOperationException){}return 1;};
        Assert.Same(marker,Assert.Throws<InvalidOperationException>(()=>Stream(b,_=>throw marker)));
        b.Render=(_,sink,_)=>{try{sink(new[]{.25f});}catch(InvalidOperationException){}throw new Exception("backend replacement");};
        Assert.Same(marker,Assert.Throws<InvalidOperationException>(()=>Stream(b,_=>throw marker)));
        AudioSink? recursive=null;Exception? nestedFailure=null;
        b.Render=(_,sink,_)=>{recursive=sink;sink(new[]{.25f});return 1;};
        var reentry=Assert.Throws<InvalidOperationException>(()=>Stream(b,_=>{try{recursive!(new[]{.5f});}catch(Exception e){nestedFailure=e;}}));
        Assert.Same(nestedFailure,reentry);
        Exception? otherThread=null;
        b.Render=(_,sink,_)=>{var worker=new Thread(()=>{try{sink(new[]{.25f});}catch(Exception e){otherThread=e;}});worker.Start();worker.Join();return 1;};
        var cross=Assert.Throws<InvalidOperationException>(()=>Stream(b,_=>{}));Assert.Same(otherThread,cross);
        using var cts=new CancellationTokenSource();int callbacks=0;
        b.Render=(_,sink,_)=>{sink(new[]{.25f});try{sink(new[]{.5f});}catch(OperationCanceledException){}return 1;};
        Assert.Throws<OperationCanceledException>(()=>Stream(b,_=>{callbacks++;cts.Cancel();},cts.Token));Assert.Equal(1,callbacks);
    }
    [Fact]
    public void SeparateNestedAndParallelStreamsRemainIndependent()
    {
        using var a=new Backend();using var b=new Backend();int nested=0;
        Assert.Equal(2,Stream(a,_=>nested=Stream(b,_=>{})));Assert.Equal(2,nested);
        using var barrier=new Barrier(2);int resultA=0,resultB=0;Exception? errorA=null,errorB=null;
        a.Render=(_,sink,_)=>{Assert.True(barrier.SignalAndWait(TimeSpan.FromSeconds(30)));sink(new[]{.25f});return 1;};
        b.Render=(_,sink,_)=>{Assert.True(barrier.SignalAndWait(TimeSpan.FromSeconds(30)));sink(new[]{-.25f,.125f});return 2;};
        var ta=new Thread(()=>{try{resultA=Stream(a,x=>Assert.Equal(.25f,x[0]));}catch(Exception e){errorA=e;}});
        var tb=new Thread(()=>{try{resultB=Stream(b,x=>Assert.Equal(-.25f,x[0]));}catch(Exception e){errorB=e;}});
        ta.Start();tb.Start();ta.Join();tb.Join();Assert.Null(errorA);Assert.Null(errorB);Assert.Equal(1,resultA);Assert.Equal(2,resultB);
    }
    [Fact]
    public void RejectsLateAndOtherThreadCallbacks()
    {
        using var b=new Backend();AudioSink? escaped=null;
        b.Render=(_,sink,_)=>{escaped=sink;sink(new[]{.25f});return 1;};int observed=0;AudioSink user=_=>observed++;
        Assert.Equal(1,Stream(b,user));Assert.Equal(1,observed);
        foreach(var field in escaped!.Target!.GetType().GetFields(BindingFlags.Instance|BindingFlags.Public|BindingFlags.NonPublic))
            Assert.NotSame(user,field.GetValue(escaped.Target));
        Assert.Throws<InvalidOperationException>(()=>escaped(new[]{.5f}));
        b.Render=(_,sink,_)=>{
            Exception? error=null;var thread=new Thread(()=>{try{sink(new[]{.25f});}catch(Exception e){error=e;}});
            thread.Start();thread.Join();throw Assert.IsType<InvalidOperationException>(error);};
        Assert.Throws<InvalidOperationException>(()=>Stream(b,_=>throw new Exception("unexpected user callback")));
    }
}
