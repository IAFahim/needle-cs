using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Needle.Samples.Editor
{
    public static class SpeakSetup
    {
        [MenuItem("Tools/Needle/Open Speak Scene")]
        public static void Open()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode || !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            if (!CopySpeechFiles()) return;
            string path = ScenePath("Speak.unity");
            if (File.Exists(path)) EditorSceneManager.OpenScene(path);
            else Build(path, NeedleSpeakerEngine.Chotu);
        }

        [MenuItem("Tools/Needle/Open Mesm Speak Scene")]
        public static void OpenMesm()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode || !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            string path = ScenePath("SpeakMesm.unity");
            if (File.Exists(path)) EditorSceneManager.OpenScene(path);
            else Build(path, NeedleSpeakerEngine.MesmV59Hq);
        }

        static string ScenePath(string fileName)
        {
            string script = AssetDatabase.FindAssets("SpeakPanel t:MonoScript", new[] { "Assets" }).Select(AssetDatabase.GUIDToAssetPath)
                .Single(found => AssetDatabase.LoadAssetAtPath<MonoScript>(found).GetClass() == typeof(SpeakPanel));
            return Path.GetDirectoryName(script).Replace('\\', '/') + "/" + fileName;
        }

        static bool CopySpeechFiles()
        {
            var required = new[] {
                "chotu/" + TextToSpeech.ModelFile, "chotu/vocab.json",
                "misaki/gb_gold.json", "misaki/gb_silver.json",
                "misaki/us_gold.json", "misaki/us_silver.json"
            }.Concat(ChotuVoice.BuiltIn.Select(voice => "chotu/voices/" + voice + ".bin"));
            string destination = Application.streamingAssetsPath;
            var missing = required.Where(file => !File.Exists(Path.Combine(destination, file))).ToArray();
            if (missing.Length == 0) return true;

            string downloads = DownloadedFiles();
            if (!Directory.Exists(downloads) && !Application.isBatchMode)
                downloads = EditorUtility.OpenFolderPanel("Select the needle-cs ref folder containing chotu and misaki", "", "");
            if (string.IsNullOrEmpty(downloads) || missing.Any(file => !File.Exists(Path.Combine(downloads, file))))
            {
                Debug.LogError("[Needle] Run tools/fetch.sh in the needle-cs folder, then choose Tools > Needle > Open Speak Scene again and select its ref folder.");
                return false;
            }

            foreach (string file in missing)
            {
                string target = Path.Combine(destination, file);
                Directory.CreateDirectory(Path.GetDirectoryName(target));
                File.Copy(Path.Combine(downloads, file), target);
            }

            AssetDatabase.Refresh();
            return true;
        }

        static string DownloadedFiles()
        {
            var package = UnityEditor.PackageManager.PackageInfo.FindForAssembly(typeof(NeedleSpeaker).Assembly);
            foreach (string path in new[] { Application.dataPath, package?.resolvedPath })
            {
                if (string.IsNullOrEmpty(path)) continue;
                for (var folder = new DirectoryInfo(path); folder != null; folder = folder.Parent)
                    if (File.Exists(Path.Combine(folder.FullName, "tools", "ref.lock")))
                        return Path.Combine(folder.FullName, "ref");
            }

            return null;
        }

        static void Build(string path, NeedleSpeakerEngine engine)
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
            var speakerObject = new GameObject("Needle Speaker");
            var output = speakerObject.AddComponent<AudioSource>();
            output.playOnAwake = false;
            var speaker = speakerObject.AddComponent<NeedleSpeaker>();
            speaker.Output = output;
            speaker.Engine = engine;
            speaker.SayOnStart = "Needle is ready to speak.";
            speakerObject.AddComponent<SpeakPanel>().Speaker = speaker;
            if (!EditorSceneManager.SaveScene(scene, path)) throw new IOException("Could not save " + path);
            Selection.activeGameObject = speakerObject;
        }
    }
}
