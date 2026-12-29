using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Events;

namespace Needle
{
    public enum NeedleBusyPolicy
    {
        AnswerLatest,
        Ignore,
        Interrupt,
    }

    [AddComponentMenu("Needle/Needle Agent")]
    [DisallowMultipleComponent]
    public sealed class NeedleAgentComponent : MonoBehaviour
    {
        [Tooltip("The agent's model, tools and personality.")]
        public NeedleAgentAsset Agent;

        [Tooltip("Scene events for each tool. Use Add Missing Tool Bindings to create them from the tool set.")]
        public List<NeedleToolBinding> Tools = new List<NeedleToolBinding>();

        [Tooltip("With an order in flight, Answer Latest keeps one waiting order, Ignore drops the new order, and Interrupt discards the current answer.")]
        public NeedleBusyPolicy WhenBusy = NeedleBusyPolicy.AnswerLatest;

        [Tooltip("Keep a copy of the last order and answer for inspection in Play mode. Each answer allocates a snapshot.")]
        public bool CaptureResults;

        [Tooltip("Print each order and answer in the Console. This also captures the result.")]
        public bool LogAnswers;

        [Header("Events")]
        [Tooltip("Runs when loading finishes and the agent can answer orders.")]
        public UnityEvent OnReady = new UnityEvent();

        [Tooltip("The tool name and its argument JSON, after the tool's own events.")]
        public NeedleCallEvent OnCall = new NeedleCallEvent();

        [Tooltip("The agent replied in words.")]
        public NeedleTextEvent OnReply = new NeedleTextEvent();

        [Tooltip("The agent withheld its calls or chose not to act. Gets the Agent asset's unsure line.")]
        public NeedleTextEvent OnUnsure = new NeedleTextEvent();

        [Tooltip("Loading or inference failed. Gets a message explaining why.")]
        public NeedleTextEvent OnFailed = new NeedleTextEvent();

        [Tooltip("Gets an order that was dropped because When Busy is set to Ignore.")]
        public NeedleTextEvent OnBusy = new NeedleTextEvent();

        public event Action<NeedleAgentResult> Answered;

        public bool IsReady => announcedReady && worker != null;
        public bool IsBusy => waiting != null || inFlight != null;
        public string LoadError { get; private set; }
        public NeedleAgentResult LastResult { get; private set; }

        AgentWorker worker;
        AgentBindings bindings;
        string unsureLine;
        string waiting;
        string inFlight;
        bool discardAnswer;
        bool announcedReady;

        void OnEnable()
        {
            LoadError = null;
            LastResult = null;
            if (Agent == null)
            {
                FailLoad("Assign an Agent asset to this Needle Agent component.");
                return;
            }

            if (Agent.Model == null || Agent.Tools == null)
            {
                FailLoad($"Assign a Model and Tool Set to the Agent asset '{Agent.name}'.");
                return;
            }

            var problems = Agent.Tools.Validate();
            if (problems.Count > 0)
            {
                FailLoad($"Fix the Tool Set '{Agent.Tools.name}'. {problems[0]}");
                return;
            }

            bindings = new AgentBindings(Agent.Tools.ToolNames(), Tools);
            unsureLine = Agent.UnsureLine ?? string.Empty;
            StartCoroutine(Load(Agent.Model, Agent.Tools.ToJson(), Agent.ToOptions(), Agent.Persona, Agent.WarmUp));
        }

        IEnumerator Load(NeedleModelAsset model, string toolsJson, AgentOptions options, string persona, bool warmUp)
        {
            var prefault = model.Prefault;
            string path = null;
            string error = null;
            yield return model.Prepare(value => path = value, message => error = message);
            if (path == null)
            {
                FailLoad(error ?? "The Needle Model asset did not provide a model file.");
                yield break;
            }

            try { worker = new AgentWorker(model, path, prefault, toolsJson, options, persona, warmUp); }
            catch (Exception exception) { FailLoad($"Could not start loading model '{path}'. {exception.Message}"); }
        }

        void OnDisable()
        {
            StopAllCoroutines();
            var current = worker;
            worker = null;
            bindings = null;
            waiting = null;
            inFlight = null;
            discardAnswer = false;
            announcedReady = false;
            current?.Dispose();
        }

        public void Ask(string order)
        {
            if (!isActiveAndEnabled || string.IsNullOrWhiteSpace(order)) return;
            if (LoadError != null)
            {
                OnFailed.Invoke(LoadError);
                return;
            }

            if (IsBusy)
            {
                if (WhenBusy == NeedleBusyPolicy.Ignore)
                {
                    OnBusy.Invoke(order);
                    return;
                }

                if (WhenBusy == NeedleBusyPolicy.Interrupt) Cancel();
            }

            waiting = order;
            if (IsReady && inFlight == null) PostWaiting(worker);
        }

        public void Cancel()
        {
            waiting = null;
            if (inFlight == null) return;
            discardAnswer = true;
            worker.Cancel();
        }

        void Update()
        {
            var current = worker;
            if (current == null) return;
            if (!announcedReady)
            {
                var error = current.LoadError;
                if (error != null)
                {
                    worker = null;
                    current.Dispose();
                    FailLoad(error);
                    return;
                }

                if (!current.IsReady) return;
                announcedReady = true;
                OnReady.Invoke();
                if (worker != current) return;
            }

            if (inFlight != null && current.TryTake(out var answer))
            {
                try
                {
                    if (!discardAnswer) Dispatch(current, answer);
                }
                finally
                {
                    if (worker == current)
                    {
                        inFlight = null;
                        discardAnswer = false;
                    }
                }
            }

            if (worker == current && inFlight == null && waiting != null) PostWaiting(current);
        }

        void PostWaiting(AgentWorker current)
        {
            if (current.TryPost(waiting))
            {
                inFlight = waiting;
                waiting = null;
            }
        }

        void Dispatch(AgentWorker current, Answer answer)
        {
            var answered = Answered;
            if (CaptureResults || LogAnswers || answered != null)
            {
                LastResult = NeedleAgentResult.Copy(inFlight, answer, bindings.Names);
                if (LogAnswers) Debug.Log($"[Needle] \"{inFlight}\" → {LastResult} ({LastResult.Confidence:0.00}, {LastResult.Milliseconds:0} ms)", this);
                if (worker != current) return;
                answered?.Invoke(LastResult);
                if (worker != current) return;
            }
            else
            {
                LastResult = null;
            }

            switch (answer.Kind)
            {
                case AnswerKind.Calls:
                    foreach (var call in answer.Calls)
                    {
                        InvokeCall(current, call);
                        if (worker != current) return;
                    }
                    break;
                case AnswerKind.Text:
                    if (OnReply.HasListeners) OnReply.Invoke(LastResult?.Text ?? answer.Text.ToString());
                    break;
                case AnswerKind.Refused:
                case AnswerKind.Declined:
                    OnUnsure.Invoke(unsureLine);
                    break;
                case AnswerKind.Failed:
                    var message = $"Could not answer the Needle order ({answer.Why}).";
                    Debug.LogError($"[Needle] {message}", this);
                    OnFailed.Invoke(message);
                    break;
            }
        }

        void InvokeCall(AgentWorker current, Call call)
        {
            var toolIndex = call.Tool;
            var tool = bindings.Tools[toolIndex];
            string arguments = null;
            if (tool != null)
            {
                tool.Binding.Called.Invoke();
                if (worker != current) return;

                if (tool.Binding.CalledWithArguments.HasListeners)
                {
                    arguments = call.Arguments.ToString();
                    tool.Binding.CalledWithArguments.Invoke(arguments);
                    if (worker != current) return;
                }

                foreach (var argument in tool.Arguments)
                {
                    InvokeArgument(call, argument);
                    if (worker != current) return;
                }
            }

            if (OnCall.HasListeners) OnCall.Invoke(bindings.Names[toolIndex], arguments ?? call.Arguments.ToString());
        }

        static void InvokeArgument(Call call, AgentBindings.Argument argument)
        {
            var binding = argument.Binding;
            switch (binding.Kind)
            {
                case NeedleArgumentKind.Number:
                    if (call.TryGetSingle(argument.Key, out var number) && !float.IsInfinity(number) && !float.IsNaN(number))
                        binding.Number.Invoke(number);
                    break;
                case NeedleArgumentKind.WholeNumber:
                    if (call.TryGetInt32(argument.Key, out var wholeNumber)) binding.WholeNumber.Invoke(wholeNumber);
                    break;
                case NeedleArgumentKind.Flag:
                    if (call.TryGetBoolean(argument.Key, out var flag)) binding.Flag.Invoke(flag);
                    break;
                case NeedleArgumentKind.Text:
                    if (binding.Text.HasListeners && call.TryGet(argument.Key, out var raw))
                        binding.Text.Invoke(call.GetString(argument.Key) ?? raw.ToString());
                    break;
            }
        }

        void FailLoad(string message)
        {
            waiting = null;
            LoadError = message;
            Debug.LogError($"[Needle] {message}", this);
            OnFailed.Invoke(message);
        }
    }
}
