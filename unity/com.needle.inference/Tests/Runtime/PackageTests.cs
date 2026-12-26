using System;
using System.Linq;
using System.Text;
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
    public sealed unsafe class SchemaLimitsGrammarTests
    {
        static string Tool(string schema) => "[{\"name\":\"pick\",\"parameters\":" + schema + "}]";

        static string Properties(int count) =>
            "{\"type\":\"object\",\"properties\":{" +
            string.Join(",", Enumerable.Range(0, count).Select(i => "\"p" + i + "\":{\"type\":\"string\"}")) +
            "},\"required\":[\"p0\",\"p" + (count - 1) + "\"]}";

        static string Value(string schema) =>
            "{\"type\":\"object\",\"properties\":{\"p0\":" + schema + "},\"required\":[\"p0\"]}";

        static string Branches(int count) =>
            "[" + string.Join(",", Enumerable.Range(0, count).Select(i => "{\"const\":\"v" + i.ToString("00") + "\"}")) + "]";

        static string Union(string keyword, int count) => "{\"" + keyword + "\":" + Branches(count) + "}";

        static bool Accepts(string schema, string arguments)
        {
            var tools = new ToolSet(Tool(schema));
            using var grammar = new Grammar(tools.Tools);
            var state = Grammar.Start(grammar.Program);
            foreach (var b in Encoding.UTF8.GetBytes("[{\"name\":\"pick\",\"arguments\":" + arguments + "}]"))
                if (!Grammar.Advance(grammar.Program, &state, b)) return false;
            return Grammar.Complete(state);
        }

        static void Reject(string schema, string limit)
        {
            var ex = Assert.Throws<NotSupportedException>(() =>
            {
                var tools = new ToolSet(Tool(schema));
                using var grammar = new Grammar(tools.Tools);
            });
            StringAssert.Contains(limit, ex.Message);
        }

        [TestCase("anyOf")]
        [TestCase("oneOf")]
        public void UnionLimitIsEnforcedAtEverySupportedDepth(string keyword)
        {
            Assert.IsTrue(Accepts(Value(Union(keyword, 16)), "{\"p0\":\"v15\"}"));
            Assert.IsFalse(Accepts(Value(Union(keyword, 16)), "{\"p0\":false}"));
            Reject(Value(Union(keyword, 17)), "16");
            Reject(Value("{\"type\":\"array\",\"items\":" + Union(keyword, 17) + "}"), "16");
        }

        [Test]
        public void ObjectLimitPreservesRequiredBitThirtyOne()
        {
            var schema = Properties(32);
            Assert.IsTrue(Accepts(schema, "{\"p0\":\"a\",\"p31\":\"b\"}"));
            Assert.IsFalse(Accepts(schema, "{}"));
            Assert.IsFalse(Accepts(schema, "{\"p0\":\"a\"}"));
            Assert.IsFalse(Accepts(schema, "{\"p0\":false,\"p31\":\"b\"}"));
            Reject(Properties(33), "32");
            Reject(Value(Properties(33)), "32");
        }

        [Test]
        public void UnselectedUnionCannotBypassTheLimit()
        {
            Reject(Value("{\"anyOf\":[{\"type\":\"string\"}],\"oneOf\":" + Branches(17) + "}"), "16");
        }

        [Test]
        public void RootPropertiesKeepPrecedenceOverSupportedUnion()
        {
            var p32 = Properties(32).TrimEnd('}');
            var schema = p32 + ",\"anyOf\":" + Branches(16) + "}";
            Assert.IsTrue(Accepts(schema, "{\"p0\":\"a\",\"p31\":\"b\"}"));
            Assert.IsFalse(Accepts(schema, "{}"));
            Reject(p32 + ",\"oneOf\":" + Branches(17) + "}", "16");
        }

        [Test]
        public void UnconstrainedObjectsKeepExistingBehavior()
        {
            Assert.IsTrue(Accepts(Value("{\"type\":\"object\"}"), "{\"p0\":{\"ordinary\":false}}"));
            Assert.IsTrue(Accepts("{\"type\":\"object\"}", "{}"));
            Assert.IsFalse(Accepts("{\"type\":\"object\"}", "{\"x\":false}"));
        }
    }
}
