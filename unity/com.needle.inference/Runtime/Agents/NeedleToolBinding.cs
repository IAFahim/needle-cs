using System;
using System.Collections.Generic;
using System.Text;
using UnityEngine;
using UnityEngine.Events;

namespace Needle
{
    public enum NeedleArgumentKind
    {
        Text,
        Number,
        WholeNumber,
        Flag,
    }

    [Serializable]
    public sealed class NeedleTextEvent : UnityEvent<string>
    {
        HashSet<UnityAction<string>> listeners;

        internal bool HasListeners => (listeners?.Count ?? 0) != 0 || GetPersistentEventCount() != 0;

        public new void AddListener(UnityAction<string> call)
        {
            base.AddListener(call);
            (listeners ??= new HashSet<UnityAction<string>>()).Add(call);
        }

        public new void RemoveListener(UnityAction<string> call)
        {
            base.RemoveListener(call);
            listeners?.Remove(call);
        }

        public new void RemoveAllListeners()
        {
            base.RemoveAllListeners();
            listeners?.Clear();
        }
    }

    [Serializable] public sealed class NeedleNumberEvent : UnityEvent<float> { }

    [Serializable] public sealed class NeedleWholeNumberEvent : UnityEvent<int> { }

    [Serializable] public sealed class NeedleFlagEvent : UnityEvent<bool> { }

    [Serializable]
    public sealed class NeedleCallEvent : UnityEvent<string, string>
    {
        HashSet<UnityAction<string, string>> listeners;

        internal bool HasListeners => (listeners?.Count ?? 0) != 0 || GetPersistentEventCount() != 0;

        public new void AddListener(UnityAction<string, string> call)
        {
            base.AddListener(call);
            (listeners ??= new HashSet<UnityAction<string, string>>()).Add(call);
        }

        public new void RemoveListener(UnityAction<string, string> call)
        {
            base.RemoveListener(call);
            listeners?.Remove(call);
        }

        public new void RemoveAllListeners()
        {
            base.RemoveAllListeners();
            listeners?.Clear();
        }
    }

    [Serializable]
    public sealed class NeedleArgumentBinding
    {
        [Tooltip("The parameter's name in the tool set.")]
        public string Parameter = string.Empty;

        [Tooltip("What kind of value to hand on.")]
        public NeedleArgumentKind Kind = NeedleArgumentKind.Text;

        public NeedleTextEvent Text = new NeedleTextEvent();
        public NeedleNumberEvent Number = new NeedleNumberEvent();
        public NeedleWholeNumberEvent WholeNumber = new NeedleWholeNumberEvent();
        public NeedleFlagEvent Flag = new NeedleFlagEvent();
    }

    [Serializable]
    public sealed class NeedleToolBinding
    {
        [Tooltip("The tool's name in the tool set.")]
        public string Tool = string.Empty;

        [Tooltip("Runs every time the agent calls this tool.")]
        public UnityEvent Called = new UnityEvent();

        [Tooltip("Runs with the call's arguments as JSON, for scripts that read them themselves.")]
        public NeedleTextEvent CalledWithArguments = new NeedleTextEvent();

        [Tooltip("Hands single arguments to their own events, after Called.")]
        public List<NeedleArgumentBinding> Arguments = new List<NeedleArgumentBinding>();
    }

    internal sealed class AgentBindings
    {
        internal readonly struct Argument
        {
            public readonly NeedleArgumentBinding Binding;
            public readonly string Key;

            public Argument(NeedleArgumentBinding binding)
            {
                Binding = binding;
                var quoted = new StringBuilder();
                JsonValue.WriteString(quoted, binding.Parameter);
                Key = quoted.ToString(1, quoted.Length - 2);
            }
        }

        internal sealed class Tool
        {
            public readonly NeedleToolBinding Binding;
            public readonly Argument[] Arguments;

            public Tool(NeedleToolBinding binding)
            {
                Binding = binding;
                var arguments = new List<Argument>(binding.Arguments.Count);
                foreach (var argument in binding.Arguments)
                    if (argument != null && !string.IsNullOrEmpty(argument.Parameter))
                        arguments.Add(new Argument(argument));
                Arguments = arguments.ToArray();
            }
        }

        public readonly string[] Names;
        public readonly Tool[] Tools;

        public AgentBindings(string[] names, List<NeedleToolBinding> bindings)
        {
            Names = names;
            Tools = new Tool[names.Length];
            foreach (var binding in bindings)
            {
                if (binding == null || string.IsNullOrEmpty(binding.Tool)) continue;
                int index = Array.IndexOf(names, binding.Tool);
                if (index >= 0 && Tools[index] == null) Tools[index] = new Tool(binding);
            }
        }
    }
}
