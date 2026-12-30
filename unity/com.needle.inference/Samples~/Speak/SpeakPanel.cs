using UnityEngine;

namespace Needle.Samples
{
    [AddComponentMenu("Needle/Samples/Speak Panel")]
    public sealed class SpeakPanel : MonoBehaviour
    {
        [Tooltip("The speaker that says the line.")]
        public NeedleSpeaker Speaker;

        [TextArea(2, 4), Tooltip("The line that is ready to speak when the scene starts.")]
        public string Line = "Hello there, traveller! Type anything, and I will say it.";

        [Min(0.5f), Tooltip("Size of the panel.")]
        public float Scale = 1.5f;

        readonly string[] voices = System.Enum.GetNames(typeof(NeedleSpeakerVoice));

        void OnGUI()
        {
            if (Speaker == null) return;
            var previousMatrix = GUI.matrix;
            var enabledBefore = GUI.enabled;
            GUI.matrix = Matrix4x4.Scale(new Vector3(Scale, Scale, 1f));
            GUILayout.BeginArea(new Rect(16f, 16f, Mathf.Min(480f, Screen.width / Scale - 32f), Screen.height / Scale - 32f), GUI.skin.box);
            bool chotu = Speaker.ActiveEngine == NeedleSpeakerEngine.Chotu;
            GUILayout.Label(Speaker.Error ?? (!Speaker.IsReady ? "Loading the voice…" : Speaker.IsSpeaking ? "Speaking: " + Speaker.CurrentLine : Speaker.IsBusy ? "Preparing speech…" : chotu ? "Type a line, pick a voice, then press Speak." : "Type a line, then press Speak."));
            Line = GUILayout.TextArea(Line, GUILayout.MinHeight(60f));
            if (chotu) Speaker.Voice = (NeedleSpeakerVoice)GUILayout.SelectionGrid((int)Speaker.Voice, voices, 4);
            else if (Speaker.ActiveEngine == NeedleSpeakerEngine.MesmV59Hq) GUILayout.Label("Mesm Heart HQ (en-US)");
            GUILayout.BeginHorizontal();
            GUI.enabled = enabledBefore && Speaker.IsReady && !string.IsNullOrWhiteSpace(Line);
            if (GUILayout.Button("Speak", GUILayout.Height(32f)))
            {
                Speaker.Stop();
                Speaker.Say(Line);
            }

            GUI.enabled = enabledBefore && Speaker.IsBusy;
            if (GUILayout.Button("Stop", GUILayout.Width(80f), GUILayout.Height(32f))) Speaker.Stop();
            GUI.enabled = enabledBefore;
            GUILayout.EndHorizontal();
            GUILayout.EndArea();
            GUI.matrix = previousMatrix;
        }
    }
}
