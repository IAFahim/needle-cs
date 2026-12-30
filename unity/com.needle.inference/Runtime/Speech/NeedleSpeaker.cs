using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Events;

namespace Needle
{
    public enum NeedleSpeakerEngine
    {
        Chotu = 0,
        MesmV59Hq = 1,
    }

    public enum NeedleSpeakerVoice
    {
        Heart,
        Bella,
        Nicole,
        Adam,
        Fenrir,
        Michael,
        Emma,
        Lewis,
    }

    [Serializable]
    public sealed class NeedleSpeakerFailed : UnityEvent<string> { }

    [AddComponentMenu("Needle/Needle Speaker")]
    public sealed class NeedleSpeaker : MonoBehaviour
    {
        static string VoiceFile(NeedleSpeakerVoice voice) => ChotuVoice.BuiltIn[(int)voice];

        [Tooltip("The Audio Source that plays the speech. Its volume, pitch and 3D settings apply.")]
        public AudioSource Output;

        [Tooltip("Speech engine, sampled when the component is enabled. Chotu remains the default.")]
        public NeedleSpeakerEngine Engine = NeedleSpeakerEngine.Chotu;

        [Tooltip("Who speaks in Chotu mode. Emma and Lewis are British, the others American.")]
        public NeedleSpeakerVoice Voice = NeedleSpeakerVoice.Heart;

        [Tooltip("Folder in Assets/StreamingAssets with the Chotu-TTS model and voices.")]
        public string ModelFolder = "chotu";

        [Tooltip("Folder in Assets/StreamingAssets with the pronunciation lexicons.")]
        public string LexiconFolder = "misaki";

        [Tooltip("Optional Mesm HQ: absolute local web/v5 installation outside Assets and Packages, containing models/v59_hq.pdn5 and frontend/us_neon.plx3. Files are verified and never downloaded by the component.")]
        public string MesmInstallationFolder = string.Empty;

        [Tooltip("Spoken once when the scene starts. Leave empty for silence.")]
        public string SayOnStart = string.Empty;

        [Tooltip("Raised with the reason when speech cannot be loaded or made.")]
        public NeedleSpeakerFailed OnFailed = new NeedleSpeakerFailed();

        sealed class LoadedSpeech : IDisposable
        {
            readonly TextToSpeech chotu;
            readonly ISpeechBackend mesm;

            public LoadedSpeech(TextToSpeech speech) => chotu = speech;
            public LoadedSpeech(ISpeechBackend speech) => mesm = speech;

            public int SampleRate => chotu != null ? chotu.SampleRate : mesm.SampleRate;

            public float[] Speak(string line, NeedleSpeakerVoice voice) => chotu != null
                ? chotu.Speak(line, VoiceFile(voice))
                : SpeechSynthesis.Speak(mesm, MesmPinnedInstallation.EngineId, MesmPinnedInstallation.Locale,
                    MesmPinnedInstallation.VoiceId, MesmModel.SampleRate, line, validateFinitePcm: true);

            public void Dispose()
            {
                if (chotu != null) chotu.Dispose();
                else mesm.Dispose();
            }
        }

        readonly Queue<(string Text, NeedleSpeakerVoice Voice)> lines = new Queue<(string, NeedleSpeakerVoice)>();
        Task<LoadedSpeech> loading;
        Task<float[]> making;
        string makingLine;
        AudioClip clip;

        public NeedleSpeakerEngine ActiveEngine { get; private set; }
        public bool IsReady => loading != null && loading.Status == TaskStatus.RanToCompletion;
        public bool IsBusy => lines.Count > 0 || making != null || IsSpeaking;
        public bool IsSpeaking => Output != null && clip != null && Output.clip == clip && Output.isPlaying;
        public string CurrentLine { get; private set; } = string.Empty;
        public string Error { get; private set; }
        public AudioClip LastClip => clip;

        public void Say(string line)
        {
            if (string.IsNullOrWhiteSpace(line) || (loading == null && Error != null)) return;
            lines.Enqueue((line, Voice));
        }

        public void Stop()
        {
            lines.Clear();
            makingLine = null;
            CurrentLine = string.Empty;
            if (IsSpeaking) Output.Stop();
        }

        void OnEnable()
        {
            Error = null;
            ActiveEngine = Engine;
            if (Output == null)
            {
                Fail("Assign an Audio Source to the Needle Speaker's Output.");
                return;
            }

            switch (ActiveEngine)
            {
                case NeedleSpeakerEngine.Chotu:
                    string model = Path.Combine(Application.streamingAssetsPath, ModelFolder);
                    string lexicon = Path.Combine(Application.streamingAssetsPath, LexiconFolder);
                    loading = Task.Run(() => new LoadedSpeech(new TextToSpeech(model, lexicon)));
                    break;
                case NeedleSpeakerEngine.MesmV59Hq:
                    string installation = MesmInstallationFolder;
                    string unityDataPath = Application.dataPath;
                    loading = Task.Run(() => new LoadedSpeech(MesmPinnedInstallation.OpenUnityHq(installation, unityDataPath)));
                    break;
                default:
                    Fail("Unknown Needle Speaker engine: " + ActiveEngine);
                    break;
            }
        }

        void Start() => Say(SayOnStart);

        void OnDisable()
        {
            Stop();
            Release(loading, making);
            loading = null;
            making = null;
            if (Output != null && Output.clip == clip) Output.clip = null;
            if (clip != null) Destroy(clip);
            clip = null;
        }

        static void Release(Task<LoadedSpeech> loaded, Task<float[]> inUse)
        {
            if (loaded == null) return;
            Task lastUse = inUse == null ? (Task)loaded : Task.WhenAll(loaded, inUse);
            lastUse.ContinueWith(finished =>
            {
                _ = finished.Exception;
                if (loaded.Status == TaskStatus.RanToCompletion) loaded.Result.Dispose();
            });
        }

        void Update()
        {
            if (loading == null || !loading.IsCompleted) return;
            if (loading.IsFaulted)
            {
                string reason = loading.Exception.GetBaseException().Message;
                loading = null;
                lines.Clear();
                Fail(reason);
                return;
            }

            if (making != null && making.IsCompleted) PlayFinishedLine();
            if (IsReady && making == null && lines.Count > 0 && !IsSpeaking) MakeNextLine(loading.Result);
        }

        void MakeNextLine(LoadedSpeech speech)
        {
            var (line, voice) = lines.Dequeue();
            Error = null;
            makingLine = line;
            making = Task.Run(() => speech.Speak(line, voice));
        }

        void PlayFinishedLine()
        {
            Task<float[]> finished = making;
            making = null;
            if (makingLine == null)
            {
                _ = finished.Exception;
                return;
            }

            if (finished.IsFaulted)
            {
                Fail(finished.Exception.GetBaseException().Message);
                return;
            }

            if (finished.Result.Length == 0 || Output == null)
            {
                Fail(Output == null ? "The Audio Source was removed." : "This line produced no audio.");
                return;
            }

            if (clip != null) Destroy(clip);
            clip = AudioClip.Create("Needle speech", finished.Result.Length, 1, loading.Result.SampleRate, false);
            if (!clip.SetData(finished.Result, 0))
            {
                Destroy(clip);
                clip = null;
                Fail("Could not write speech to the audio clip.");
                return;
            }

            CurrentLine = makingLine;
            Output.clip = clip;
            Output.Play();
        }

        void Fail(string reason)
        {
            Error = reason;
            Debug.LogError("[Needle] " + reason, this);
            OnFailed.Invoke(reason);
        }
    }
}
