using System;
using System.Collections;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Threading;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;
using Object = UnityEngine.Object;

namespace Needle.Unity.PlayMode.Tests
{
    public sealed class AgentComponentTests
    {
        const string TimerOrder = "set a timer for 12 minutes";
        static TimeSpan Timeout => TimeSpan.FromMinutes(3);

        GameObject owner;
        NeedleModelAsset modelAsset;
        NeedleToolSet tools;
        NeedleAgentAsset agentAsset;
        NeedleAgentComponent agent;
        NeedleToolBinding binding;
        NeedleArgumentBinding minutes;

        [SetUp]
        public void SetUp()
        {
            string model = PlayModeAssets.FromEnvOrRepo("NEEDLE_MODEL", "ref/hf/needle3.cact");
            Assert.That(model, Is.Not.Null.And.Not.Empty, "Set NEEDLE_MODEL to needle3.cact or run tools/fetch.sh.");
            Assert.IsTrue(File.Exists(model), $"Needle 3 model is missing at '{model}'. Run tools/fetch.sh.");

            modelAsset = ScriptableObject.CreateInstance<NeedleModelAsset>();
            modelAsset.FileName = Path.GetFullPath(model);
            modelAsset.Prefault = false;
            tools = ScriptableObject.CreateInstance<NeedleToolSet>();
            var timer = new NeedleToolDefinition { Name = "set_timer", Description = "Start a countdown timer." };
            timer.Parameters.Add(new NeedleToolParameter
            {
                Name = "minutes", Type = NeedleParameterType.Integer, Description = "How long the timer runs, in minutes."
            });
            tools.Tools.Add(timer);
            var message = new NeedleToolDefinition { Name = "send_message", Description = "Send a text message to a contact." };
            message.Parameters.Add(new NeedleToolParameter { Name = "recipient", Description = "Who gets the message." });
            message.Parameters.Add(new NeedleToolParameter { Name = "message", Description = "What the message says." });
            tools.Tools.Add(message);

            agentAsset = ScriptableObject.CreateInstance<NeedleAgentAsset>();
            agentAsset.Model = modelAsset;
            agentAsset.Tools = tools;
            agentAsset.Threads = PlayModeAssets.Threads;

            owner = new GameObject("Needle agent test");
            owner.SetActive(false);
            agent = owner.AddComponent<NeedleAgentComponent>();
            agent.Agent = agentAsset;
            binding = new NeedleToolBinding { Tool = "set_timer" };
            minutes = new NeedleArgumentBinding { Parameter = "minutes", Kind = NeedleArgumentKind.WholeNumber };
            binding.Arguments.Add(minutes);
            agent.Tools.Add(binding);
        }

        [TearDown]
        public void TearDown()
        {
            if (owner != null)
            {
                owner.SetActive(false);
                Object.Destroy(owner);
            }
            if (agentAsset != null) Object.Destroy(agentAsset);
            if (tools != null) Object.Destroy(tools);
            if (modelAsset != null) Object.Destroy(modelAsset);
        }

        [UnityTest]
        public IEnumerator AnOrderFiresTheToolsEventsWithItsArguments()
        {
            int mainThread = Thread.CurrentThread.ManagedThreadId;
            int stage = 0;
            int gotMinutes = 0;
            string arguments = null;
            NeedleAgentResult snapshot = null;
            agent.OnReady.AddListener(() => Assert.AreEqual(0, stage++));
            agent.Answered += result => { Assert.AreEqual(1, stage++); snapshot = result; };
            binding.Called.AddListener(() => Assert.AreEqual(2, stage++));
            minutes.WholeNumber.AddListener(value =>
            {
                Assert.AreEqual(3, stage++);
                Assert.AreEqual(mainThread, Thread.CurrentThread.ManagedThreadId);
                gotMinutes = value;
            });
            agent.OnCall.AddListener((tool, json) =>
            {
                Assert.AreEqual(4, stage++);
                Assert.AreEqual("set_timer", tool);
                arguments = json;
            });

            owner.SetActive(true);
            agent.Ask(TimerOrder);
            yield return WaitUntilIdle();
            Assert.AreEqual(5, stage);
            Assert.AreEqual(12, gotMinutes);
            Assert.AreEqual("12", JsonValue.Parse(arguments).Get("minutes").Text);
            Assert.AreSame(snapshot, agent.LastResult);
            Assert.AreEqual(TimerOrder, snapshot.Order);
            Assert.AreEqual(AnswerKind.Calls, snapshot.Kind);
        }

        [UnityTest]
        public IEnumerator DisablingWhileLoadingDropsQueuedAndDisabledOrders()
        {
            int calls = 0;
            binding.Called.AddListener(() => calls++);
            owner.SetActive(true);
            agent.Ask(TimerOrder);
            Assert.IsTrue(agent.IsBusy);

            agent.enabled = false;
            agent.Ask(TimerOrder);
            Assert.IsFalse(agent.IsBusy);
            Assert.IsFalse(agent.IsReady);

            agent.enabled = true;
            yield return WaitUntilReady();
            Assert.IsFalse(agent.IsBusy);
            Assert.AreEqual(0, calls);

            agent.Ask(TimerOrder);
            yield return WaitUntilIdle();
            Assert.AreEqual(1, calls);
        }

        [UnityTest]
        public IEnumerator DisablingInToolCallbackStopsDispatchAndDropsTheNextOrder()
        {
            int called = 0;
            int laterEvents = 0;
            binding.Called.AddListener(() =>
            {
                called++;
                agent.Ask(TimerOrder);
                Assert.IsTrue(agent.IsBusy);
                agent.enabled = false;
                agent.enabled = true;
            });
            binding.CalledWithArguments.AddListener(_ => laterEvents++);
            minutes.WholeNumber.AddListener(_ => laterEvents++);
            agent.OnCall.AddListener((_, __) => laterEvents++);

            owner.SetActive(true);
            agent.Ask(TimerOrder);
            yield return WaitUntilIdle();
            yield return WaitUntilReady();
            Assert.AreEqual(1, called);
            Assert.AreEqual(0, laterEvents);
            Assert.IsFalse(agent.IsBusy);
        }

        [UnityTest]
        public IEnumerator IgnoreAndInterruptHandleAnUntakenAnswer()
        {
            int calls = 0;
            int gotMinutes = 0;
            string dropped = null;
            minutes.WholeNumber.AddListener(value => { calls++; gotMinutes = value; });
            agent.OnBusy.AddListener(value => dropped = value);
            owner.SetActive(true);
            yield return WaitUntilReady();

            const string replacement = "set a timer for 23 minutes";
            agent.WhenBusy = NeedleBusyPolicy.Ignore;
            agent.Ask(TimerOrder);
            agent.Ask(replacement);
            yield return WaitUntilIdle();
            Assert.AreEqual(replacement, dropped);
            Assert.AreEqual(1, calls);
            Assert.AreEqual(12, gotMinutes);

            agent.WhenBusy = NeedleBusyPolicy.Interrupt;
            agent.Ask(TimerOrder);
            agent.Ask(replacement);
            yield return WaitUntilIdle();
            Assert.AreEqual(2, calls);
            Assert.AreEqual(23, gotMinutes);
        }

        [UnityTest]
        public IEnumerator WarmPostPollAndIntegerDispatchAllocateNoMainThreadMemory()
        {
            int calls = 0;
            int gotMinutes = 0;
            minutes.WholeNumber.AddListener(value => { calls++; gotMinutes = value; });
            owner.SetActive(true);
            yield return WaitUntilReady();

            var update = typeof(NeedleAgentComponent).GetMethod("Update", BindingFlags.Instance | BindingFlags.NonPublic)
                .CreateDelegate(typeof(Action), agent) as Action;
            var clock = new Stopwatch();
            for (int i = 0; i < 3; i++)
            {
                clock.Restart();
                agent.Ask(TimerOrder);
                while (agent.IsBusy && clock.Elapsed < Timeout)
                {
                    update();
                    Thread.Yield();
                }
                Assert.IsFalse(agent.IsBusy);
            }
            Assert.AreEqual(3, calls);

            clock.Restart();
            var before = GC.GetAllocatedBytesForCurrentThread();
            agent.Ask(TimerOrder);
            while (agent.IsBusy && clock.Elapsed < Timeout)
            {
                update();
                Thread.Yield();
            }
            var allocated = GC.GetAllocatedBytesForCurrentThread() - before;

            Assert.IsFalse(agent.IsBusy);
            Assert.AreEqual(4, calls);
            Assert.AreEqual(12, gotMinutes);
            Assert.AreEqual(0, allocated, "warm submission, polling and typed dispatch");
        }

        IEnumerator WaitUntilReady()
        {
            var clock = Stopwatch.StartNew();
            while (!agent.IsReady && clock.Elapsed < Timeout)
            {
                Assert.IsNull(agent.LoadError);
                yield return null;
            }
            Assert.IsTrue(agent.IsReady, "The agent did not become ready.");
        }

        IEnumerator WaitUntilIdle()
        {
            var clock = Stopwatch.StartNew();
            while (agent.IsBusy && clock.Elapsed < Timeout)
            {
                Assert.IsNull(agent.LoadError);
                yield return null;
            }
            Assert.IsNull(agent.LoadError);
            Assert.IsFalse(agent.IsBusy, "The order did not finish.");
        }
    }
}
