using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using UnityEditor;

namespace Needle.EditorTools
{
    public static class NeedleAgentExport
    {
        const string Menu = "Needle/Export Agent JSON...";

        public static bool CanExport => Selection.count == 1 && Selection.activeObject is NeedleAgentAsset;

        [MenuItem(Menu, true)]
        static bool CanChooseFile() => CanExport;

        [MenuItem(Menu)]
        static void ChooseFile()
        {
            var agent = Selection.activeObject as NeedleAgentAsset;
            string path = EditorUtility.SaveFilePanel("Export Needle Agent", "", "agent", "json");
            if (string.IsNullOrEmpty(path)) return;
            try
            {
                Save(agent, path);
            }
            catch (Exception error)
            {
                EditorUtility.DisplayDialog("Needle export failed", error.Message, "OK");
            }
        }

        public static void Write(string directory)
        {
            if (!CanExport)
                throw new InvalidOperationException("Select one Needle Agent asset in the Project window.");
            if (string.IsNullOrEmpty(directory) || !Path.IsPathFullyQualified(directory) || !Directory.Exists(directory))
                throw new DirectoryNotFoundException("Choose an existing empty folder with an absolute path.");
            if (Directory.GetFileSystemEntries(directory).Length != 0)
                throw new IOException("Choose an empty folder for the Needle agent.");
            Save((NeedleAgentAsset)Selection.activeObject, Path.Combine(directory, "agent.json"));
        }

        internal static void Save(NeedleAgentAsset agent, string path)
        {
            if (agent == null) throw new InvalidOperationException("Select a Needle Agent asset.");
            if (!string.Equals(Path.GetExtension(path), ".json", StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("Choose a .json destination.");
            if (agent.Model == null || agent.Tools == null)
                throw new InvalidOperationException("Assign a Model and Tool Set on the Agent.");
            var model = agent.Model;
            if (!Regex.IsMatch(model.FileName ?? "", @"\A(?!(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])\.)[A-Za-z0-9_-][A-Za-z0-9_.-]*\.cact\z"))
                throw new InvalidOperationException("Use a plain model file name such as needle3.cact without directories.");
            if (model.ExpectedBytes < -1)
                throw new InvalidOperationException("Set Expected Bytes to -1 or a nonnegative byte count.");
            if (agent.Threads < 1 || agent.Threads > 8 || agent.OnlyBestTools < 0 ||
                !(agent.RefuseBelow >= 0 && agent.RefuseBelow <= 1))
                throw new InvalidOperationException("Use 1 to 8 Threads, nonnegative Only Best Tools and Refuse Below between 0 and 1.");

            CheckPublicText(agent.Persona);
            CheckPublicText(agent.UnsureLine);
            var problems = agent.Tools.Validate();
            if (problems.Count > 0) throw new InvalidOperationException(string.Join("\n", problems));
            if (agent.Tools.Json == null)
            {
                foreach (var tool in agent.Tools.Tools)
                    foreach (var parameter in tool.Parameters)
                        if (!Enum.IsDefined(typeof(NeedleParameterType), parameter.Type))
                            throw new InvalidOperationException("Choose a supported parameter type in the Tool Set.");
            }
            var tools = agent.Tools.ToJson();
            using var schema = JsonDocument.Parse(tools, new JsonDocumentOptions { AllowDuplicateProperties = false });
            CheckTools(schema.RootElement);
            var set = new ToolSet(tools);
            using (var grammar = new Grammar(set.Tools)) { }
            var json = JsonValue.Object(new Dictionary<string, JsonValue>
            {
                ["version"] = JsonValue.Num("1"),
                ["model"] = JsonValue.Str(model.FileName),
                ["prefault"] = JsonValue.Bool(model.Prefault),
                ["expectedBytes"] = JsonValue.Num(model.ExpectedBytes.ToString(CultureInfo.InvariantCulture)),
                ["persona"] = JsonValue.Str(agent.Persona ?? ""),
                ["unsureLine"] = JsonValue.Str(agent.UnsureLine ?? ""),
                ["refuseBelow"] = JsonValue.Num(agent.RefuseBelow.ToString("R", CultureInfo.InvariantCulture)),
                ["remember"] = JsonValue.Bool(agent.Remember),
                ["think"] = JsonValue.Bool(agent.Think),
                ["knowsTheDate"] = JsonValue.Bool(agent.KnowsTheDate),
                ["threads"] = JsonValue.Num(agent.Threads.ToString(CultureInfo.InvariantCulture)),
                ["onlyBestTools"] = JsonValue.Num(agent.OnlyBestTools.ToString(CultureInfo.InvariantCulture)),
                ["warmUp"] = JsonValue.Bool(agent.WarmUp),
                ["tools"] = JsonValue.Parse(tools)
            });
            if (File.Exists(path) || Directory.Exists(path))
                throw new IOException("Choose a new .json file. The destination already exists.");
            var temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
            try
            {
                File.WriteAllText(temporary, json.ToString(), new UTF8Encoding(false, true));
                File.Move(temporary, path);
            }
            finally
            {
                File.Delete(temporary);
            }
        }

        static void CheckTools(JsonElement value, bool inSchema = false)
        {
            switch (value.ValueKind)
            {
                case JsonValueKind.String:
                    CheckPublicText(value.GetString());
                    break;
                case JsonValueKind.Array:
                    foreach (var item in value.EnumerateArray()) CheckTools(item, inSchema);
                    break;
                case JsonValueKind.Object:
                    foreach (var field in value.EnumerateObject())
                    {
                        if (!inSchema && field.Name is not ("type" or "function" or "name" or "description" or "parameters" or "strict"))
                            throw new InvalidOperationException("Keep only function definitions in the Tool Set. Remove provider-specific metadata.");
                        if (Regex.IsMatch(field.Name, @"\A(?:api[-_]?key|authorization|bearer|(?:access[-_]?)?token|password|(?:client[-_]?)?secret|credentials?|headers?|endpoint|instanceID|assetPath)\z", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant))
                            throw new InvalidOperationException("Remove credentials, host settings and Unity references from the Tool Set.");
                        CheckPublicText(field.Name);
                        CheckTools(field.Value, inSchema || field.Name == "parameters");
                    }
                    break;
            }
        }

        static void CheckPublicText(string text)
        {
            if (Regex.IsMatch(text ?? "", @"(?:\b(?:api[-_ ]?key|password|token|secret|authorization)\s*[:=]|\bbearer\s+\S+|\b[A-Z]:[\\/]|\\\\|(?:^|[\s=])/(?:[^/\s]+/)+|\b(?:file|https?)://)", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant))
                throw new InvalidOperationException("Remove credentials, URLs and machine paths from the Persona, Unsure Line and tool text before exporting.");
        }
    }
}
