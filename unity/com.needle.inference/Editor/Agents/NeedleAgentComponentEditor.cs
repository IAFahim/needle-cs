using System;
using System.Collections.Generic;
using UnityEditor;
using UnityEngine;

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
            IReadOnlyList<NeedleToolDefinition> definitions;
            var problems = tools.Validate();
            if (problems.Count > 0)
            {
                EditorGUILayout.HelpBox($"Fix Tool Set '{tools.name}'. {problems[0]}", MessageType.Warning);
                return;
            }
            definitions = tools.GetDefinitions();

            var names = new HashSet<string>(StringComparer.Ordinal);
            var alreadyBound = new HashSet<string>(StringComparer.Ordinal);
            foreach (var definition in definitions) names.Add(definition.Name);
            foreach (var binding in component.Tools)
            {
                if (binding == null || !names.Contains(binding.Tool))
                    EditorGUILayout.HelpBox($"Binding '{binding?.Tool}' has no matching tool.", MessageType.Warning);
                else if (!alreadyBound.Add(binding.Tool))
                    EditorGUILayout.HelpBox($"Only the first binding for '{binding.Tool}' runs.", MessageType.Warning);
            }

            var missing = new List<NeedleToolDefinition>();
            foreach (var definition in definitions)
                if (!alreadyBound.Contains(definition.Name)) missing.Add(definition);
            if (missing.Count == 0) return;

            using (new EditorGUI.DisabledScope(Application.isPlaying || EditorUtility.IsPersistent(component)))
            {
                if (!GUILayout.Button("Add Missing Tool Bindings")) return;

                Undo.RecordObject(component, "Add Needle tool bindings");
                foreach (var definition in missing)
                {
                    var binding = new NeedleToolBinding { Tool = definition.Name };
                    foreach (var parameter in definition.Parameters)
                    {
                        binding.Arguments.Add(new NeedleArgumentBinding
                        {
                            Parameter = parameter.Name,
                            Kind = parameter.Type switch
                            {
                                NeedleParameterType.Integer => NeedleArgumentKind.WholeNumber,
                                NeedleParameterType.Number => NeedleArgumentKind.Number,
                                NeedleParameterType.Flag => NeedleArgumentKind.Flag,
                                _ => NeedleArgumentKind.Text
                            }
                        });
                    }
                    component.Tools.Add(binding);
                }
                PrefabUtility.RecordPrefabInstancePropertyModifications(component);
                EditorUtility.SetDirty(component);
            }
        }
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
