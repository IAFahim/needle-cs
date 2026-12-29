using System;
using System.IO;
using UnityEditor;
using UnityEngine;
using Needle;

namespace Needle.Editor
{
    public sealed class NeedlePrefixBaker : EditorWindow
    {
        [SerializeField] string modelPath = "";
        [SerializeField] string toolsPath = "";
        [SerializeField] string systemPrompt = "";
        [SerializeField] int contextSize = 2048;
        string resultMessage;
        MessageType resultType;

        [MenuItem("Needle/Bake Primed Prefix...")]
        public static void BakeFromDialog()
        {
            GetWindow<NeedlePrefixBaker>("Bake Primed Prefix");
        }

        void OnGUI()
        {
            EditorGUILayout.HelpBox("Use the same model, tool list, system prompt and context size as the game. Automatic date insertion must be off.", MessageType.Info);

            string model = ChooseFile("Needle model (.cact)", modelPath, Application.streamingAssetsPath, "cact");
            string tools = ChooseFile("Tool set (.json)", toolsPath,
                string.IsNullOrEmpty(model) ? Application.streamingAssetsPath : Path.GetDirectoryName(model), "json");
            int context = EditorGUILayout.IntField("Context size", contextSize);
            EditorGUILayout.LabelField("System prompt");
            string system = EditorGUILayout.TextArea(systemPrompt, GUILayout.MinHeight(60f));
            if (model != modelPath || tools != toolsPath || context != contextSize || system != systemPrompt)
            {
                Undo.RecordObject(this, "Change Primed Prefix Settings");
                modelPath = model;
                toolsPath = tools;
                contextSize = context;
                systemPrompt = system;
                resultMessage = null;
            }

            using (new EditorGUI.DisabledScope(string.IsNullOrEmpty(modelPath) || string.IsNullOrEmpty(toolsPath)))
            {
                if (GUILayout.Button("Bake Primed Prefix")) ChooseDestinationAndBake();
            }
            if (!string.IsNullOrEmpty(resultMessage)) EditorGUILayout.HelpBox(resultMessage, resultType);
        }

        static string ChooseFile(string label, string path, string directory, string extension)
        {
            EditorGUILayout.BeginHorizontal();
            EditorGUILayout.LabelField(label, path);
            if (GUILayout.Button("Browse...", GUILayout.Width(80f)))
            {
                string selected = EditorUtility.OpenFilePanel(label, directory, extension);
                if (!string.IsNullOrEmpty(selected)) path = selected;
            }
            EditorGUILayout.EndHorizontal();
            return path;
        }

        void ChooseDestinationAndBake()
        {
            string outputPath = EditorUtility.SaveFilePanel("Save primed prefix", Path.GetDirectoryName(modelPath), Path.GetFileNameWithoutExtension(modelPath) + ".prefix", "prefix");
            if (string.IsNullOrEmpty(outputPath)) return;
            if (File.Exists(outputPath) && !EditorUtility.DisplayDialog("Replace Primed Prefix",
                "Replace " + outputPath + "?", "Replace", "Cancel")) return;

            try
            {
                BakePrimedPrefix(modelPath, File.ReadAllText(toolsPath), outputPath, systemPrompt, contextSize);
                resultMessage = "Saved primed prefix to " + outputPath;
                resultType = MessageType.Info;
            }
            catch (Exception e)
            {
                resultMessage = e.Message;
                resultType = MessageType.Error;
            }
        }

        public static string BakePrimedPrefix(string modelPath, string toolsJson, string outputPath)
        {
            return BakePrimedPrefix(modelPath, toolsJson, outputPath, string.Empty, 2048);
        }

        public static string BakePrimedPrefix(string modelPath, string toolsJson, string outputPath, string system, int context)
        {
            if (string.IsNullOrEmpty(modelPath))
            {
                throw new ArgumentException("model path is required", "modelPath");
            }
            if (string.IsNullOrEmpty(toolsJson))
            {
                throw new ArgumentException("tool set JSON is required", "toolsJson");
            }
            if (string.IsNullOrEmpty(outputPath))
            {
                throw new ArgumentException("output path is required", "outputPath");
            }
            if (context < 1)
            {
                throw new ArgumentOutOfRangeException("context");
            }

            NeedleOptions options = new NeedleOptions
            {
                Context = context,
                System = system,
                AutoDate = false,
                RetrievalTopK = int.MaxValue,
                Threading = ThreadPolicy.Game.WithThreads(Math.Clamp(Environment.ProcessorCount / 2, 1, 8)),
            };

            var result = PrimedPrefixBaker.Bake(modelPath, toolsJson, outputPath, options, includeModelOpenInBuildTime: true);
            if (result.ValidationError != null)
            {
                throw new InvalidOperationException(result.ValidationError);
            }
            UnityEngine.Debug.Log("[Needle] primed prefix: " + result.Tokens + " tokens in " + result.BuildMs.ToString("F1") + " ms, wrote " + result.BytesWritten + " bytes -> " + outputPath);
            UnityEngine.Debug.Log("[Needle] primed prefix: restored " + result.Tokens + " tokens in " + result.RestoreMs.ToString("F1") + " ms (context " + context + ")");
            if (result.RestoreMs > 50)
            {
                UnityEngine.Debug.LogWarning("[Needle] primed prefix restore took " + result.RestoreMs.ToString("F1") + " ms, above the 50 ms N64 budget on this machine.");
            }
            AssetDatabase.Refresh();
            return outputPath;
        }
    }
}
