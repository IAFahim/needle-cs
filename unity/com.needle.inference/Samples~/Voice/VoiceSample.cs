using System.IO;
using System.Text;
using Needle;
using UnityEngine;

namespace Needle.Samples
{
    public class VoiceSample : MonoBehaviour
    {
        public string ClipFile = "test.wav";
        [Tooltip("Whistle worker threads. 0 = automatic: half the logical cores, capped at 4 (4 threads where the box has headroom, 2 on a 4-core laptop). Set 1-4 to force a count.")]
        public int Threads = 0;
        Whistle whistle;
        Model model;
        readonly PushToTalk talk = new PushToTalk();
        readonly byte[] text = new byte[4096];
        readonly WordSlice[] words = new WordSlice[256];
        float[] clip;
        int head;
        bool held;
        string transcript;
        bool transcriptTruncated;
        Vector2 transcriptScroll;
        GUIStyle transcriptStyle;
        void OnEnable()
        {
            var modelPath = Path.Combine(Application.streamingAssetsPath, "whistle.cact");
            var clipPath = Path.Combine(Application.streamingAssetsPath, ClipFile);
            if (!File.Exists(modelPath)) { Debug.LogError($"Whistle model missing: {modelPath}"); enabled = false; return; }
            if (!File.Exists(clipPath)) { Debug.LogError($"Voice clip missing: {clipPath}"); enabled = false; return; }
            model = Model.Open(modelPath);
            whistle = new Whistle(model, ThreadPolicy.Game.WithThreads(ResolveThreads()));
            clip = Wav.Read(clipPath);
        }
        int ResolveThreads() => Threads > 0 ? System.Math.Max(1, System.Math.Min(4, Threads)) : DefaultThreads();

        static int DefaultThreads()
        {
            int cores = System.Math.Max(1, System.Environment.ProcessorCount);
            return System.Math.Max(1, System.Math.Min(4, cores / 2));
        }
        public bool TriggerClip()
        {
            if (whistle == null || clip == null) return false;
            talk.Hold();
            head = 0;
            held = true;
            return true;
        }
        void Update()
        {
            if (whistle == null) return;
#if ENABLE_LEGACY_INPUT_MANAGER
            if (Input.GetKeyDown(KeyCode.V)) TriggerClip();
#endif
            if (held)
            {
                var rooms = new System.Span<float>(clip, head, System.Math.Min(1600, clip.Length - head));
                held = talk.Write(rooms) && head + 1600 < clip.Length;
                head += rooms.Length;
                if (!held) Release();
            }
        }
        void OnGUI()
        {
            if (whistle == null) return;
            if (GUI.Button(new Rect(16f, 16f, 220f, 34f), "Run Voice Sample (" + ClipFile + ")"))
                TriggerClip();
            if (transcript == null) return;

            if (transcriptStyle == null) transcriptStyle = new GUIStyle(GUI.skin.label) { wordWrap = true };
            GUILayout.BeginArea(new Rect(16f, 60f, Mathf.Min(460f, Screen.width - 32f), Screen.height - 76f), GUI.skin.box);
            GUILayout.Label("Transcript");
            transcriptScroll = GUILayout.BeginScrollView(transcriptScroll);
            GUILayout.Label(transcript, transcriptStyle);
            GUILayout.EndScrollView();
            if (transcriptTruncated) GUILayout.Label("The transcript was shortened.");
            GUILayout.EndArea();
        }
        void Release()
        {
            var speech = talk.Release(whistle, text, words);
            transcript = Encoding.UTF8.GetString(text, 0, speech.Utf8Length);
            transcriptTruncated = speech.Truncated;
            transcriptScroll = Vector2.zero;
        }
        void OnDisable()
        {
            whistle?.Dispose();
            whistle = null;
            model?.Dispose();
            model = null;
        }
    }
}
