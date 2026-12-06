using NUnit.Framework;
using UnityEngine;

namespace Needle.Unity.Tests
{
    public sealed class AgentAssetTests
    {
        NeedleToolSet tools;
        NeedleAgentAsset agent;

        [SetUp]
        public void SetUp()
        {
            tools = ScriptableObject.CreateInstance<NeedleToolSet>();
            agent = ScriptableObject.CreateInstance<NeedleAgentAsset>();
        }

        [TearDown]
        public void TearDown()
        {
            if (tools.Json != null) Object.DestroyImmediate(tools.Json);
            Object.DestroyImmediate(tools);
            Object.DestroyImmediate(agent);
        }

        [Test]
        public void ToolListBecomesJsonTheEngineAccepts()
        {
            const string description = "Walk to a \"place\".\nQuickly.";
            var move = new NeedleToolDefinition { Name = "move_to", Description = description };
            move.Parameters.Add(new NeedleToolParameter { Name = "place", Description = "Where to go." });
            move.Parameters.Add(new NeedleToolParameter
            {
                Name = "speed", Type = NeedleParameterType.Choice, Options = new[] { "walk", "run" }, Required = false
            });
            tools.Tools.Add(move);
            var wait = new NeedleToolDefinition { Name = "wait", Description = "Do nothing for a while." };
            wait.Parameters.Add(new NeedleToolParameter { Name = "seconds", Type = NeedleParameterType.Number });
            tools.Tools.Add(wait);

            Assert.IsEmpty(tools.Validate());
            var parsed = new ToolSet(tools.ToJson());
            Assert.AreEqual(2, parsed.Tools.Count);
            Assert.AreEqual(description, parsed.Tools[0].GetString("description"));
            var schema = parsed.Tools[0].Get("parameters");
            Assert.AreEqual("[\"place\"]", schema.Get("required").ToString());
            Assert.AreEqual("[\"walk\",\"run\"]", schema.Get("properties").Get("speed").Get("enum").ToString());

            tools.Json = new TextAsset(tools.ToJson());
            CollectionAssert.AreEqual(new[] { "move_to", "wait" }, tools.ToolNames());
            CollectionAssert.AreEqual(new[] { "place", "speed" }, tools.ParameterNames("move_to"));
        }

        [Test]
        public void ImportedFunctionProvidesOriginalNamesAndArgumentKinds()
        {
            tools.Json = new TextAsset(
                "{\"type\":\"function\",\"function\":{\"name\":\"Set\\u0054imer\",\"parameters\":{\"type\":\"object\",\"properties\":" +
                "{\"Minutes\":{\"type\":\"integer\"},\"volume\":{\"type\":\"number\"},\"repeat\":{\"type\":\"boolean\"},\"label\":{\"type\":\"string\"}}," +
                "\"required\":[\"Minutes\"]}}}");

            Assert.IsEmpty(tools.Validate());
            var definition = tools.GetDefinitions()[0];
            Assert.AreEqual("SetTimer", definition.Name);
            Assert.AreEqual("Minutes", definition.Parameters[0].Name);
            Assert.AreEqual(NeedleParameterType.Integer, definition.Parameters[0].Type);
            Assert.IsTrue(definition.Parameters[0].Required);
            Assert.AreEqual(NeedleParameterType.Number, definition.Parameters[1].Type);
            Assert.AreEqual(NeedleParameterType.Flag, definition.Parameters[2].Type);
            Assert.AreEqual(NeedleParameterType.Text, definition.Parameters[3].Type);
            Assert.IsFalse(definition.Parameters[3].Required);
        }

        [TestCase("[{\"name\":\"broken\"}")]
        [TestCase("[{\"name\":12}]")]
        [TestCase("[]")]
        [TestCase("[{\"name\":\"invalid\",\"parameters\":{\"anyOf\":[]}}]")]
        public void ValidationReportsInvalidImportedSchema(string json)
        {
            tools.Json = new TextAsset(json);
            Assert.IsNotEmpty(tools.Validate());
        }

        [Test]
        public void ValidationNamesWhatADesignerGotWrong()
        {
            Assert.IsNotEmpty(tools.Validate(), "an empty set");
            var tool = new NeedleToolDefinition { Name = "Move To", Description = "" };
            tool.Parameters.Add(new NeedleToolParameter { Name = "speed", Type = NeedleParameterType.Choice });
            tools.Tools.Add(tool);
            var problems = tools.Validate();
            Assert.IsTrue(problems.Exists(p => p.Contains("snake_case")), string.Join("\n", problems));
            Assert.IsTrue(problems.Exists(p => p.Contains("no description")), string.Join("\n", problems));
            Assert.IsTrue(problems.Exists(p => p.Contains("at least one option")), string.Join("\n", problems));
        }

        [Test]
        public void AgentAssetMapsToEngineOptions()
        {
            var options = agent.ToOptions();
            Assert.AreEqual(0.3f, options.RefuseBelow, 1e-6f);
            Assert.IsTrue(options.Stateless);
            Assert.AreEqual(2, options.Threading.Value.Threads);
            Assert.AreEqual(Toggle.Off, options.AutoDate);
            agent.Remember = true;
            agent.Think = false;
            agent.RefuseBelow = 0f;
            options = agent.ToOptions();
            Assert.IsFalse(options.Stateless);
            Assert.AreEqual(AgentOptions.NoReasoning, options.ReasoningBudget);
            Assert.Less(options.RefuseBelow, 0f, "0 in the Inspector means never refuse");
        }
    }
}
