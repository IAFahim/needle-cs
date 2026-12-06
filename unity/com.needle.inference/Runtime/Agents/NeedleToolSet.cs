using System;
using System.Collections.Generic;
using System.Text;
using UnityEngine;

namespace Needle
{
    public enum NeedleParameterType
    {
        Text,
        Integer,
        Number,
        Flag,
        Choice,
    }

    [Serializable]
    public sealed class NeedleToolParameter
    {
        [Tooltip("Name the model fills in, in snake_case, for example minutes or target_name.")]
        public string Name = "value";

        [Tooltip("What kind of value it is. Choice limits it to the options below.")]
        public NeedleParameterType Type = NeedleParameterType.Text;

        [Tooltip("What the value means, in a few words. The model reads this, so a clear description raises its confidence.")]
        public string Description = string.Empty;

        [Tooltip("The model must always fill it in.")]
        public bool Required = true;

        [Tooltip("Allowed values when Type is set to Choice. Enter one value per item.")]
        public string[] Options = Array.Empty<string>();
    }

    [Serializable]
    public sealed class NeedleToolDefinition
    {
        [Tooltip("Name of the action, in snake_case, for example move_to or attack.")]
        public string Name = "new_tool";

        [Tooltip("What the action does, in one sentence. The model reads this to decide when to use it.")]
        [TextArea(1, 4)]
        public string Description = string.Empty;

        public List<NeedleToolParameter> Parameters = new List<NeedleToolParameter>();
    }

    [CreateAssetMenu(menuName = "Needle/Tool Set", fileName = "Tools", order = 101)]
    public sealed class NeedleToolSet : ScriptableObject
    {
        [Tooltip("An optional tools JSON file in OpenAI function format. When set, it is used instead of the list below.")]
        public TextAsset Json;

        public List<NeedleToolDefinition> Tools = new List<NeedleToolDefinition>();

        public IReadOnlyList<NeedleToolDefinition> GetDefinitions()
        {
            if (Json == null) return Tools;

            var root = JsonValue.Parse(Json.text);
            var entries = root.Kind == JsonKind.Array ? root.Items : new List<JsonValue> { root };
            if (entries.Count == 0) throw new FormatException("Add at least one tool to the JSON file.");

            var definitions = new List<NeedleToolDefinition>(entries.Count);
            var names = new HashSet<string>(StringComparer.Ordinal);
            foreach (var entry in entries)
            {
                var tool = entry.Get("function") is { Kind: JsonKind.Object } wrapped ? wrapped : entry;
                var name = tool.GetString("name");
                if (string.IsNullOrWhiteSpace(name))
                    throw new FormatException($"JSON tool {definitions.Count + 1} needs a name.");
                if (!names.Add(name))
                    throw new FormatException($"Two JSON tools are called '{name}'.");

                var definition = new NeedleToolDefinition { Name = name, Description = tool.GetString("description") ?? string.Empty };
                var schema = tool.Get("parameters");
                if (schema != null)
                {
                    var type = schema.Get("type");
                    if (schema.Kind != JsonKind.Object || (type != null && (type.Kind != JsonKind.String || type.Text != "object")) ||
                        schema.Get("properties") is not { Kind: JsonKind.Object } properties)
                        throw new FormatException($"JSON tool '{name}' needs an object parameters schema with properties.");

                    var required = schema.Get("required")?.Items;
                    foreach (var property in properties.Members)
                    {
                        var parameter = property.Value;
                        definition.Parameters.Add(new NeedleToolParameter
                        {
                            Name = property.Key,
                            Type = ParameterType(parameter),
                            Description = parameter.GetString("description") ?? string.Empty,
                            Required = required != null && required.Exists(value => value.Text == property.Key),
                            Options = parameter.Get("enum") is { Kind: JsonKind.Array } choices
                                ? choices.Items.FindAll(choice => choice.Kind == JsonKind.String).ConvertAll(choice => choice.Text).ToArray()
                                : Array.Empty<string>()
                        });
                    }
                }
                definitions.Add(definition);
            }
            return definitions;
        }

        public string[] ToolNames()
        {
            var definitions = GetDefinitions();
            var names = new string[definitions.Count];
            for (int i = 0; i < definitions.Count; i++) names[i] = definitions[i].Name;
            return names;
        }

        public string[] ParameterNames(string tool)
        {
            foreach (var definition in GetDefinitions())
            {
                if (definition.Name != tool) continue;
                var names = new string[definition.Parameters.Count];
                for (int i = 0; i < names.Length; i++) names[i] = definition.Parameters[i].Name;
                return names;
            }
            return Array.Empty<string>();
        }

        public string ToJson()
        {
            if (Json != null) return Json.text;
            var b = new StringBuilder(256);
            b.Append('[');
            for (int i = 0; i < Tools.Count; i++)
            {
                var tool = Tools[i];
                if (i > 0) b.Append(',');
                b.Append("{\"name\":");
                JsonValue.WriteString(b, tool.Name ?? string.Empty);
                b.Append(",\"description\":");
                JsonValue.WriteString(b, tool.Description ?? string.Empty);
                b.Append(",\"parameters\":{\"type\":\"object\",\"properties\":{");
                var required = new List<string>();
                for (int p = 0; p < tool.Parameters.Count; p++)
                {
                    var parameter = tool.Parameters[p];
                    if (p > 0) b.Append(',');
                    JsonValue.WriteString(b, parameter.Name ?? string.Empty);
                    b.Append(":{\"type\":");
                    JsonValue.WriteString(b, JsonType(parameter.Type));
                    if (!string.IsNullOrEmpty(parameter.Description))
                    {
                        b.Append(",\"description\":");
                        JsonValue.WriteString(b, parameter.Description);
                    }
                    if (parameter.Type == NeedleParameterType.Choice && parameter.Options != null && parameter.Options.Length > 0)
                    {
                        b.Append(",\"enum\":[");
                        for (int o = 0; o < parameter.Options.Length; o++)
                        {
                            if (o > 0) b.Append(',');
                            JsonValue.WriteString(b, parameter.Options[o] ?? string.Empty);
                        }
                        b.Append(']');
                    }
                    b.Append('}');
                    if (parameter.Required) required.Add(parameter.Name);
                }
                b.Append("},\"required\":[");
                for (int r = 0; r < required.Count; r++)
                {
                    if (r > 0) b.Append(',');
                    JsonValue.WriteString(b, required[r] ?? string.Empty);
                }
                b.Append("]}}");
            }
            b.Append(']');
            return b.ToString();
        }

        public List<string> Validate()
        {
            var problems = new List<string>();
            if (Json != null)
            {
                try { GetDefinitions(); }
                catch (FormatException error) { problems.Add(error.Message); }
                return problems;
            }
            if (Tools.Count == 0) problems.Add("Add at least one tool.");
            var seen = new HashSet<string>();
            for (int i = 0; i < Tools.Count; i++)
            {
                var tool = Tools[i];
                if (tool == null)
                {
                    problems.Add($"Tool {i + 1} is empty.");
                    continue;
                }
                if (!IsIdentifier(tool.Name)) problems.Add($"Rename tool {i + 1} ('{tool.Name}') using snake_case.");
                if (!seen.Add(tool.Name)) problems.Add("Two tools are called '" + tool.Name + "'.");
                if (string.IsNullOrWhiteSpace(tool.Description)) problems.Add($"Tool '{tool.Name}' has no description. Describe when the model should choose it.");
                var parameters = new HashSet<string>();
                foreach (var parameter in tool.Parameters)
                {
                    if (parameter == null)
                    {
                        problems.Add($"Tool '{tool.Name}' has an empty parameter.");
                        continue;
                    }
                    if (!IsIdentifier(parameter.Name)) problems.Add($"Use snake_case for parameter '{parameter.Name}' on tool '{tool.Name}'.");
                    if (!parameters.Add(parameter.Name)) problems.Add("Tool '" + tool.Name + "' has two parameters called '" + parameter.Name + "'.");
                    if (parameter.Type == NeedleParameterType.Choice)
                    {
                        if (parameter.Options == null || parameter.Options.Length == 0)
                            problems.Add($"Choice '{parameter.Name}' on tool '{tool.Name}' needs at least one option.");
                        else
                        {
                            var options = new HashSet<string>(StringComparer.Ordinal);
                            foreach (var option in parameter.Options)
                                if (string.IsNullOrWhiteSpace(option) || !options.Add(option))
                                    problems.Add($"Choice '{parameter.Name}' on tool '{tool.Name}' has an empty or duplicate option.");
                        }
                    }
                }
            }
            return problems;
        }

        static string JsonType(NeedleParameterType type)
        {
            switch (type)
            {
                case NeedleParameterType.Integer: return "integer";
                case NeedleParameterType.Number: return "number";
                case NeedleParameterType.Flag: return "boolean";
                default: return "string";
            }
        }

        static NeedleParameterType ParameterType(JsonValue parameter) => parameter.GetString("type") switch
        {
            "integer" => NeedleParameterType.Integer,
            "number" => NeedleParameterType.Number,
            "boolean" => NeedleParameterType.Flag,
            "string" when parameter.Get("enum") is { Kind: JsonKind.Array } => NeedleParameterType.Choice,
            _ => NeedleParameterType.Text
        };

        static bool IsIdentifier(string name)
        {
            if (string.IsNullOrEmpty(name) || name[0] < 'a' || name[0] > 'z') return false;
            foreach (char c in name)
                if (c != '_' && (c < 'a' || c > 'z') && (c < '0' || c > '9')) return false;
            return ToolSet.SnakeCase(name) == name;
        }
    }
}
