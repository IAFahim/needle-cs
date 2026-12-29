using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using UnityEditor;
using UnityEngine;

[assembly: InternalsVisibleTo("Needle.Unity.Tests")]

namespace Needle.EditorTools
{
    [CustomEditor(typeof(NeedleAgentComponent))]
    sealed class NeedleAgentComponentEditor : Editor
    {
        string order = string.Empty;

        public override void OnInspectorGUI()
        {
            var component = (NeedleAgentComponent)target;
            DrawDefaultInspector();

            var configuration = component.Agent;
            if (configuration == null)
                EditorGUILayout.HelpBox("Create an Agent from Assets > Create > Needle and assign it here.", MessageType.Warning);
            else if (configuration.Model == null || configuration.Tools == null)
                EditorGUILayout.HelpBox("Assign a Model and Tool Set on the Agent asset.", MessageType.Warning);
            else
                DrawBindings(component, configuration.Tools);

            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Try an Order", EditorStyles.boldLabel);
            using (new EditorGUI.DisabledScope(!Application.isPlaying || !component.isActiveAndEnabled || component.LoadError != null))
            {
                using (new EditorGUILayout.HorizontalScope())
                {
                    order = EditorGUILayout.TextField("Order", order);
                    if (GUILayout.Button("Ask", GUILayout.Width(60))) component.Ask(order);
                }
            }

            if (!Application.isPlaying) return;
            if (component.LoadError != null)
                EditorGUILayout.HelpBox(component.LoadError, MessageType.Error);
            else
                EditorGUILayout.LabelField("State", !component.isActiveAndEnabled ? "Disabled" :
                    !component.IsReady ? "Loading…" : component.IsBusy ? "Answering…" : "Ready");

            var last = component.LastResult;
            if (last != null)
            {
                EditorGUILayout.LabelField("Last Order", last.Order);
                EditorGUILayout.LabelField("Answer", last.ToString(), EditorStyles.wordWrappedLabel);
                EditorGUILayout.LabelField("Confidence", $"{last.Confidence:0.00} ({last.Milliseconds:0} ms)");
            }
            else if (!component.CaptureResults && !component.LogAnswers)
                EditorGUILayout.HelpBox("Enable Capture Results to show the last answer here.", MessageType.None);

            Repaint();
        }

        static void DrawBindings(NeedleAgentComponent component, NeedleToolSet tools)
        {
            var problems = tools.Validate();
            if (problems.Count > 0)
            {
                EditorGUILayout.HelpBox($"Fix Tool Set '{tools.name}'. {problems[0]}", MessageType.Warning);
                return;
            }
            var plan = NeedleBindingPlan.Compare(tools.GetDefinitions(), component.Tools);
            foreach (var warning in plan.Warnings)
                EditorGUILayout.HelpBox(warning, MessageType.Warning);
            if (!plan.HasAdditions) return;

            using (new EditorGUI.DisabledScope(Application.isPlaying || EditorUtility.IsPersistent(component)))
            {
                if (!GUILayout.Button("Add Missing Tool and Argument Bindings")) return;

                Undo.RecordObject(component, "Add Needle tool and argument bindings");
                plan.AddTo(component.Tools);
                PrefabUtility.RecordPrefabInstancePropertyModifications(component);
                EditorUtility.SetDirty(component);
            }
        }
    }

    internal sealed class NeedleBindingPlan
    {
        readonly List<(string Name, NeedleToolBinding Binding, List<NeedleToolParameter> Parameters)> additions =
            new List<(string, NeedleToolBinding, List<NeedleToolParameter>)>();

        internal List<string> Warnings { get; } = new List<string>();
        internal bool HasAdditions => additions.Count != 0;

        internal static NeedleBindingPlan Compare(IReadOnlyList<NeedleToolDefinition> definitions, IReadOnlyList<NeedleToolBinding> bindings)
        {
            var plan = new NeedleBindingPlan();
            var names = new HashSet<string>(StringComparer.Ordinal);
            var byName = new Dictionary<string, NeedleToolBinding>(StringComparer.Ordinal);
            var ambiguous = new HashSet<string>(StringComparer.Ordinal);
            foreach (var definition in definitions) names.Add(definition.Name);
            foreach (var binding in bindings)
            {
                if (binding == null || !names.Contains(binding.Tool))
                    plan.Warnings.Add($"Binding '{binding?.Tool}' has no matching tool. Review its name or remove it manually.");
                else if (!byName.TryAdd(binding.Tool, binding) && ambiguous.Add(binding.Tool))
                    plan.Warnings.Add($"More than one binding uses tool '{binding.Tool}'. Only the first runs. Resolve the duplicate before adding arguments.");
            }

            foreach (var definition in definitions)
            {
                if (ambiguous.Contains(definition.Name)) continue;
                byName.TryGetValue(definition.Name, out var binding);
                plan.CompareArguments(definition, binding);
            }
            return plan;
        }

        void CompareArguments(NeedleToolDefinition definition, NeedleToolBinding binding)
        {
            var declared = new Dictionary<string, NeedleToolParameter>(StringComparer.Ordinal);
            var ambiguous = new HashSet<string>(StringComparer.Ordinal);
            foreach (var parameter in definition.Parameters)
                if (!declared.TryAdd(parameter.Name, parameter) && ambiguous.Add(parameter.Name))
                    Warnings.Add($"Tool '{definition.Name}' declares parameter '{parameter.Name}' more than once. Fix the Tool Set to bind it.");

            var bound = new HashSet<string>(StringComparer.Ordinal);
            if (binding != null)
            {
                foreach (var argument in binding.Arguments)
                {
                    if (argument == null || string.IsNullOrEmpty(argument.Parameter) || !declared.TryGetValue(argument.Parameter, out var parameter))
                        Warnings.Add($"Argument binding '{argument?.Parameter}' on '{definition.Name}' has no matching parameter. Review its name or remove it manually.");
                    else if (!bound.Add(argument.Parameter))
                        Warnings.Add($"More than one argument binding on '{definition.Name}' uses parameter '{argument.Parameter}'. Review which listeners should run.");
                    else if (!ambiguous.Contains(argument.Parameter) && argument.Kind != KindOf(parameter.Type))
                        Warnings.Add($"Argument binding '{argument.Parameter}' on '{definition.Name}' uses {argument.Kind}. The Tool Set declares {KindOf(parameter.Type)}.");
                }
            }

            var missing = new List<NeedleToolParameter>();
            foreach (var parameter in definition.Parameters)
                if (!ambiguous.Contains(parameter.Name) && !bound.Contains(parameter.Name)) missing.Add(parameter);
            if (binding == null || missing.Count != 0)
                additions.Add((definition.Name, binding, missing));
        }

        internal void AddTo(List<NeedleToolBinding> bindings)
        {
            foreach (var addition in additions)
            {
                var binding = addition.Binding ?? new NeedleToolBinding { Tool = addition.Name };
                foreach (var parameter in addition.Parameters)
                    binding.Arguments.Add(new NeedleArgumentBinding { Parameter = parameter.Name, Kind = KindOf(parameter.Type) });
                if (addition.Binding == null)
                    bindings.Add(binding);
            }
        }

        static NeedleArgumentKind KindOf(NeedleParameterType type) => type switch
        {
            NeedleParameterType.Integer => NeedleArgumentKind.WholeNumber,
            NeedleParameterType.Number => NeedleArgumentKind.Number,
            NeedleParameterType.Flag => NeedleArgumentKind.Flag,
            _ => NeedleArgumentKind.Text
        };
    }

    [CustomPropertyDrawer(typeof(NeedleArgumentBinding))]
    sealed class NeedleArgumentBindingDrawer : PropertyDrawer
    {
        public override float GetPropertyHeight(SerializedProperty property, GUIContent label)
        {
            float height = EditorGUIUtility.singleLineHeight;
            if (property.isExpanded)
            {
                var bindingEvent = EventProperty(property);
                height += 2 * (EditorGUIUtility.standardVerticalSpacing + EditorGUIUtility.singleLineHeight);
                height += EditorGUIUtility.standardVerticalSpacing + EditorGUI.GetPropertyHeight(bindingEvent, true);
            }
            return height;
        }

        public override void OnGUI(Rect position, SerializedProperty property, GUIContent label)
        {
            var name = property.FindPropertyRelative(nameof(NeedleArgumentBinding.Parameter));
            var kind = property.FindPropertyRelative(nameof(NeedleArgumentBinding.Kind));
            var bindingEvent = EventProperty(property);
            label = EditorGUI.BeginProperty(position, label, property);
            position.height = EditorGUIUtility.singleLineHeight;
            property.isExpanded = EditorGUI.Foldout(position, property.isExpanded,
                string.IsNullOrEmpty(name.stringValue) ? label : new GUIContent(name.stringValue), true);
            if (property.isExpanded)
            {
                using (new EditorGUI.IndentLevelScope())
                {
                    DrawField(ref position, name);
                    DrawField(ref position, kind);
                    DrawField(ref position, bindingEvent);
                }
            }
            EditorGUI.EndProperty();
        }

        static void DrawField(ref Rect position, SerializedProperty property)
        {
            position.y += position.height + EditorGUIUtility.standardVerticalSpacing;
            position.height = EditorGUI.GetPropertyHeight(property, true);
            EditorGUI.PropertyField(position, property, true);
        }

        static SerializedProperty EventProperty(SerializedProperty property)
        {
            var kind = property.FindPropertyRelative(nameof(NeedleArgumentBinding.Kind));
            return property.FindPropertyRelative(((NeedleArgumentKind)kind.enumValueIndex).ToString());
        }
    }
}
