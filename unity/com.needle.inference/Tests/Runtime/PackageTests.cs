using System;
using Needle.BurstKernels;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.Assemblies;

namespace Needle.Unity.Tests
{
    public sealed class PackageTests
    {
        static bool IsCoreClrDesktopEditor =>
            Environment.Version.Major >= 8 &&
            (Application.platform == RuntimePlatform.LinuxEditor ||
             Application.platform == RuntimePlatform.WindowsEditor ||
             Application.platform == RuntimePlatform.OSXEditor);

        [Test]
        public void ModelAndKernelExportsShareTheSourceAssembly()
        {
            var engine = typeof(Model).Assembly;
            Assert.AreEqual("Needle.Inference", engine.GetName().Name);
            Assert.AreNotSame(engine, typeof(BurstKernelInstaller).Assembly);
            foreach (var assembly in CurrentAssemblies.GetLoadedAssemblies())
                Assert.AreNotEqual("Needle.Inference.Net10", assembly.GetName().Name);
#if NET10_0_OR_GREATER && !ENABLE_IL2CPP
            Assert.AreSame(engine, typeof(Net10KernelExports).Assembly);
#endif
        }

        [Test]
        public void CoreClrEditorRunsTheNet10Kernels()
        {
            if (!IsCoreClrDesktopEditor)
                Assert.Ignore("Only a CoreCLR desktop Editor uses the managed SIMD source (this one: .NET " + Environment.Version + ", " + Application.platform + ").");
            if (Environment.GetEnvironmentVariable("NEEDLE_FORCE_BURST") != null)
                Assert.Ignore("NEEDLE_FORCE_BURST is set, so the Burst provider is expected instead.");
            BurstKernelInstaller.EnsureInstalled();
            string describe = NeedleRuntime.Describe();
            Debug.Log("[needle] " + describe);
            StringAssert.StartsWith("net10-unmanaged", Kernels.Provider,
                "Expected the compiled inference assembly to provide the kernels in a CoreCLR Editor. " + describe);
        }

        [Test]
        public void KernelTableIsInstalledOnEveryRuntime()
        {
            BurstKernelInstaller.EnsureInstalled();
            Assert.IsTrue(Kernels.IsInstalled, "No kernel provider installed. " + NeedleRuntime.Describe());
            Assert.IsTrue(Kernels.Active.MatMulRows != 0, "KernelTable.MatMulRows is empty. " + NeedleRuntime.Describe());
            Assert.IsTrue(Kernels.Active.Softmax != 0, "KernelTable.Softmax is empty. " + NeedleRuntime.Describe());
        }
    }
}
