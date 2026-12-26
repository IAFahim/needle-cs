using System.IO;
using System.Linq;
using Needle.EditorTools;
using NUnit.Framework;
using Selection = UnityEditor.Selection;
using UnityEditor.PackageManager;
using UnityEngine;

namespace Needle.Unity.Tests
{
    public sealed class AgentExportTests
    {
        NeedleAgentAsset agent;
        string path;
        string directory;
        Object[] previousSelection;

        [SetUp]
        public void SetUp()
        {
            previousSelection = Selection.objects;
            directory = Directory.CreateTempSubdirectory("needle-agent-").FullName;
            path = Path.Combine(directory, "agent.json");
            agent = ScriptableObject.CreateInstance<NeedleAgentAsset>();
            agent.Model = ScriptableObject.CreateInstance<NeedleModelAsset>();
            agent.Tools = ScriptableObject.CreateInstance<NeedleToolSet>();
        }

        [TearDown]
        public void TearDown()
        {
            Selection.objects = previousSelection;
            Directory.Delete(directory, true);
            if (agent.Tools.Json != null) Object.DestroyImmediate(agent.Tools.Json);
            Object.DestroyImmediate(agent.Tools);
            Object.DestroyImmediate(agent.Model);
            Object.DestroyImmediate(agent);
        }

        [Test]
        public void ExportMatchesPortableAgent()
        {
            agent.Model.FileName = "needle3.cact";
            agent.Model.Prefault = false;
            agent.Model.ExpectedBytes = 5000000000L;
            agent.Persona = "Guard \"A\".\nStay here.";
            agent.UnsureLine = "Repeat?";
            agent.RefuseBelow = 0;
            agent.Remember = true;
            agent.Think = false;
            agent.KnowsTheDate = true;
            agent.Threads = 3;
            agent.OnlyBestTools = 1;
            agent.WarmUp = false;
            agent.Tools.Json = new TextAsset(
                "{\"type\":\"function\",\"function\":{\"name\":\"SetLight\",\"parameters\":{\"type\":\"object\",\"properties\":{\"RoomName\":{\"type\":\"string\",\"enum\":[\"den\",\"hall\"]}},\"required\":[\"RoomName\"]}}}");

            Selection.activeObject = agent;
            Assert.IsTrue(NeedleAgentExport.CanExport);
            NeedleAgentExport.Write(directory);
            var package = PackageInfo.FindForAssembly(typeof(NeedleAgentAsset).Assembly);
            var fixture = Path.Combine(package.resolvedPath, "Documentation~", "agent.json");
            CollectionAssert.AreEqual(File.ReadAllBytes(fixture), File.ReadAllBytes(path));
        }

        string PathLimitSchema(int first, int second)
        {
            string Branches(int start, int count) => string.Join(",", Enumerable.Range(start, count)
                .Select(i => "{\"const\":\"v" + i.ToString("00") + "\"}"));
            return "{\"name\":\"ChooseValue\",\"parameters\":{\"type\":\"object\",\"properties\":{\"ValueName\":{\"anyOf\":[{\"anyOf\":[" +
                Branches(0, first) + "]},{\"anyOf\":[" + Branches(first, second) +
                "]}]}},\"required\":[\"ValueName\"]}}";
        }

        [Test]
        public void ValidGrammarExportsOriginalSchema()
        {
            agent.Tools.Json = new TextAsset(PathLimitSchema(8, 8));
            NeedleAgentExport.Save(agent, path);
            Assert.AreEqual(JsonValue.Parse(agent.Tools.Json.text).ToString(),
                JsonValue.Parse(File.ReadAllText(path)).Get("tools").ToString());
            var tools = new ToolSet(agent.Tools.Json.text);
            using var grammar = new Grammar(tools.Tools);
            CollectionAssert.AreEqual(new[] { path }, Directory.GetFileSystemEntries(directory));
        }

        [Test]
        public void TooManyGrammarPathsLeaveNoFiles()
        {
            agent.Tools.Json = new TextAsset(PathLimitSchema(9, 8));
            var error = Assert.Throws<System.NotSupportedException>(() => NeedleAgentExport.Save(agent, path));
            StringAssert.Contains("16", error.Message);
            Assert.IsEmpty(Directory.GetFileSystemEntries(directory));
            Selection.activeObject = agent;
            Assert.Throws<System.NotSupportedException>(() => NeedleAgentExport.Write(directory));
            Assert.IsEmpty(Directory.GetFileSystemEntries(directory));
            File.WriteAllText(path, "original");
            Assert.Throws<System.NotSupportedException>(() => NeedleAgentExport.Save(agent, path));
            Assert.AreEqual("original", File.ReadAllText(path));
            CollectionAssert.AreEqual(new[] { path }, Directory.GetFileSystemEntries(directory));
        }

        [Test]
        public void DesignerListExportsTheSameSchemaAsTheWorker()
        {
            agent.Tools.Tools.Add(new NeedleToolDefinition { Name = "wait", Description = "Stay here." });
            NeedleAgentExport.Save(agent, path);
            var json = JsonValue.Parse(File.ReadAllText(path));
            Assert.AreEqual(agent.Tools.ToJson(), json.Get("tools").ToString());
            Assert.AreEqual(agent.ToOptions().RefuseBelow, float.Parse(json.Get("refuseBelow").Text, System.Globalization.CultureInfo.InvariantCulture));
        }

        [Test]
        public void SelectionAndFolderAreCheckedAgainAtWriteTime()
        {
            Selection.activeObject = agent;
            Assert.IsTrue(NeedleAgentExport.CanExport);
            Selection.activeObject = agent.Model;
            Assert.IsFalse(NeedleAgentExport.CanExport);
            Assert.Throws<System.InvalidOperationException>(() => NeedleAgentExport.Write(directory));
            Selection.objects = new Object[] { agent, agent.Model };
            Assert.IsFalse(NeedleAgentExport.CanExport);
            Selection.objects = new Object[] { agent };
            Assert.Throws<DirectoryNotFoundException>(() => NeedleAgentExport.Write("."));
            Assert.Throws<DirectoryNotFoundException>(() => NeedleAgentExport.Write(Path.Combine(directory, "missing")));
            Assert.IsEmpty(Directory.GetFileSystemEntries(directory));
        }

        [Test]
        public void ExistingFilesAndUsedFoldersArePreserved()
        {
            agent.Tools.Tools.Add(new NeedleToolDefinition { Name = "wait", Description = "Stay here." });
            File.WriteAllText(path, "original");
            Selection.activeObject = agent;
            Assert.Throws<IOException>(() => NeedleAgentExport.Write(directory));
            Assert.Throws<IOException>(() => NeedleAgentExport.Save(agent, path));
            Assert.AreEqual("original", File.ReadAllText(path));
            CollectionAssert.AreEqual(new[] { path }, Directory.GetFileSystemEntries(directory));
        }

        [TestCase(0, 0, 0f, -1L)]
        [TestCase(9, 0, 0f, -1L)]
        [TestCase(1, -1, 0f, -1L)]
        [TestCase(1, 0, float.NaN, -1L)]
        [TestCase(1, 0, 1.1f, -1L)]
        [TestCase(1, 0, 0f, -2L)]
        public void InvalidAgentSettingsLeaveNoFiles(int threads, int topK, float floor, long bytes)
        {
            agent.Threads = threads;
            agent.OnlyBestTools = topK;
            agent.RefuseBelow = floor;
            agent.Model.ExpectedBytes = bytes;
            agent.Tools.Tools.Add(new NeedleToolDefinition { Name = "wait", Description = "Stay here." });
            Assert.Throws<System.InvalidOperationException>(() => NeedleAgentExport.Save(agent, path));
            Assert.IsEmpty(Directory.GetFileSystemEntries(directory));
        }

        [Test]
        public void AnUnknownParameterKindMustNotTurnIntoAString()
        {
            var tool = new NeedleToolDefinition { Name = "wait", Description = "Stay here." };
            tool.Parameters.Add(new NeedleToolParameter { Name = "minutes", Type = (NeedleParameterType)999 });
            agent.Tools.Tools.Add(tool);
            Assert.Throws<System.InvalidOperationException>(() => NeedleAgentExport.Save(agent, path));
            Assert.IsEmpty(Directory.GetFileSystemEntries(directory));
        }

        [Test]
        public void NestedCredentialsAreRejectedEvenInAnActiveParameterSchema()
        {
            agent.Tools.Json = new TextAsset(
                "{\"name\":\"wait\",\"parameters\":{\"type\":\"object\",\"properties\":{\"value\":{\"type\":\"string\",\"apiKey\":\"private-value\"}}}}");
            var error = Assert.Throws<System.InvalidOperationException>(() => NeedleAgentExport.Save(agent, path));
            StringAssert.DoesNotContain("private-value", error.Message);
            Assert.IsEmpty(Directory.GetFileSystemEntries(directory));
        }

        [TestCase("provider_config")]
        [TestCase("api_key")]
        [TestCase("authorization")]
        [TestCase("password")]
        [TestCase("assetPath")]
        public void PrivateToolMetadataCannotBeCopied(string field)
        {
            agent.Tools.Json = new TextAsset("{\"name\":\"wait\",\"" + field + "\":\"private-value\"}");
            var error = Assert.Throws<System.InvalidOperationException>(() => NeedleAgentExport.Save(agent, path));
            StringAssert.DoesNotContain("private-value", error.Message);
            Assert.IsEmpty(Directory.GetFileSystemEntries(directory));
        }

        [TestCase("API key: test-value")]
        [TestCase("Bearer test-value")]
        [TestCase(@"C:\Users\player\model.cact")]
        [TestCase("/home/player/game")]
        public void PrivatePromptTextIsRejectedWithoutEchoingIt(string text)
        {
            agent.Persona = text;
            agent.Tools.Tools.Add(new NeedleToolDefinition { Name = "wait", Description = "Stay here." });
            var error = Assert.Throws<System.InvalidOperationException>(() => NeedleAgentExport.Save(agent, path));
            StringAssert.DoesNotContain(text, error.Message);
            Assert.IsEmpty(Directory.GetFileSystemEntries(directory));
        }

        [TestCase("NUL.cact")]
        [TestCase("bad.cact\n")]
        [TestCase("model.bin")]
        [TestCase("../needle3.cact")]
        [TestCase("/private/needle3.cact")]
        [TestCase(@"C:\models\needle3.cact")]
        [TestCase("https://host/model.cact?token=example")]
        public void InvalidModelLeavesDestinationIntact(string name)
        {
            File.WriteAllText(path, "original");
            agent.Model.FileName = name;
            var error = Assert.Throws<System.InvalidOperationException>(() => NeedleAgentExport.Save(agent, path));
            StringAssert.Contains("file name", error.Message);
            Assert.AreEqual("original", File.ReadAllText(path));
        }

        [Test]
        public void InvalidToolsLeaveDestinationIntact()
        {
            File.WriteAllText(path, "original");
            agent.Tools.Json = new TextAsset("[]");
            Assert.Throws<System.InvalidOperationException>(() => NeedleAgentExport.Save(agent, path));
            Assert.AreEqual("original", File.ReadAllText(path));
        }
    }
}
