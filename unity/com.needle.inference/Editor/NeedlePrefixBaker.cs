using System;
using System.IO;
using UnityEditor;
using UnityEngine;
using Needle;

namespace Needle.Editor
{
    public static class NeedlePrefixBaker
    {
        [MenuItem("Needle/Bake Primed Prefix...")]
        public static void BakeFromDialog()
        {
            string modelPath = EditorUtility.OpenFilePanel("Needle model (.cact)", Application.streamingAssetsPath, "cact");
            if (string.IsNullOrEmpty(modelPath))
            {
                return;
            }
            string toolsPath = EditorUtility.OpenFilePanel("Tool set (.json)", Path.GetDirectoryName(modelPath), "json");
            if (string.IsNullOrEmpty(toolsPath))
            {
                return;
            }
            string outputPath = EditorUtility.SaveFilePanel("Save primed prefix", Path.GetDirectoryName(modelPath), Path.GetFileNameWithoutExtension(modelPath) + ".prefix", "prefix");
            if (string.IsNullOrEmpty(outputPath))
            {
                return;
            }
            BakePrimedPrefix(modelPath, File.ReadAllText(toolsPath), outputPath);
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
