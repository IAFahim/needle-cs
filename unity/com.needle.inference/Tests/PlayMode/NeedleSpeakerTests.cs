using System.Collections;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;

namespace Needle.Unity.PlayMode.Tests
{
    public sealed class NeedleSpeakerTests
    {
        const float Timeout = 60f;
        GameObject owner;
        NeedleSpeaker speaker;

        [SetUp]
        public void SetUp()
        {
            owner = new GameObject("Needle speaker test");
            owner.SetActive(false);
            speaker = owner.AddComponent<NeedleSpeaker>();
            speaker.Output = owner.AddComponent<AudioSource>();
            speaker.Output.volume = 0f;
        }

        [TearDown]
        public void TearDown() => Object.Destroy(owner);

        void UseDownloadedVoice()
        {
            string model = PlayModeAssets.FromEnvOrRepo("NEEDLE_CHOTU", "ref/chotu");
            string lexicon = PlayModeAssets.FromEnvOrRepo("NEEDLE_MISAKI", "ref/misaki");
            PlayModeAssets.Require(Path.Combine(model, TextToSpeech.ModelFile), "Chotu model");
            PlayModeAssets.Require(Path.Combine(lexicon, "us_gold.json"), "Misaki lexicon");
            speaker.ModelFolder = Path.GetFullPath(model);
            speaker.LexiconFolder = Path.GetFullPath(lexicon);
        }

        [UnityTest]
        public IEnumerator SaysALineThroughTheAudioSource()
        {
            UseDownloadedVoice();
            speaker.SayOnStart = "Studio is ready.";
            owner.SetActive(true);
            yield return WaitForLine("Studio is ready.");

            AudioClip clip = speaker.LastClip;
            var samples = new float[clip.samples];
            Assert.IsTrue(clip.GetData(samples, 0));
            Assert.AreEqual(24000, clip.frequency);
            Assert.Greater(clip.length, 0.7f);
            Assert.Less(clip.length, 4f);
            Assert.Greater(samples.Max(), 0.1f);
            Assert.AreSame(clip, speaker.Output.clip);
        }

        [UnityTest]
        public IEnumerator EveryVoiceSpeaksAndSoundsDifferent()
        {
            UseDownloadedVoice();
            owner.SetActive(true);
            var lengths = new System.Collections.Generic.HashSet<int>();
            foreach (NeedleSpeakerVoice voice in System.Enum.GetValues(typeof(NeedleSpeakerVoice)))
            {
                speaker.Stop();
                speaker.Voice = voice;
                speaker.Say("This is my voice.");
                AudioClip previous = speaker.LastClip;
                float start = Time.realtimeSinceStartup;
                while (speaker.LastClip == previous && Time.realtimeSinceStartup - start < Timeout) yield return null;
                Assert.AreNotSame(previous, speaker.LastClip, voice + " did not speak. " + speaker.Error);
                var pcm = new float[speaker.LastClip.samples];
                Assert.IsTrue(speaker.LastClip.GetData(pcm, 0));
                Assert.Greater(pcm.Max(), 0.1f, voice.ToString());
                lengths.Add(speaker.LastClip.samples);
            }

            Assert.Greater(lengths.Count, 4);
        }

        [UnityTest]
        public IEnumerator StopDiscardsPendingSpeechAndAllowsAnotherLine()
        {
            UseDownloadedVoice();
            owner.SetActive(true);
            speaker.Say("Cancel this line.");
            speaker.Say("Cancel this one too.");
            yield return null;
            speaker.Stop();
            speaker.Say("Keep this line.");
            yield return WaitForLine("Keep this line.");
            speaker.Stop();
            Assert.IsFalse(speaker.IsBusy);
            Assert.IsEmpty(speaker.CurrentLine);
            owner.SetActive(false);
            Assert.IsNull(speaker.Output.clip);
        }

        [UnityTest]
        public IEnumerator ReportsMissingVoiceFiles()
        {
            speaker.ModelFolder = "no-such-voice";
            string heard = null;
            speaker.OnFailed.AddListener(reason => heard = reason);
            LogAssert.Expect(LogType.Error, new Regex("no-such-voice"));
            owner.SetActive(true);
            float start = Time.realtimeSinceStartup;
            while (heard == null && Time.realtimeSinceStartup - start < Timeout) yield return null;
            StringAssert.Contains("no-such-voice", heard);
            Assert.IsFalse(speaker.IsReady);
        }

        [Test]
        public void ChotuRemainsTheSerializedDefault()
        {
            Assert.AreEqual(0, (int)NeedleSpeakerEngine.Chotu);
            Assert.AreEqual(NeedleSpeakerEngine.Chotu, speaker.Engine);
            Assert.AreEqual(NeedleSpeakerVoice.Heart, speaker.Voice);
            Assert.AreEqual("chotu", speaker.ModelFolder);
            Assert.AreEqual("misaki", speaker.LexiconFolder);
            Assert.IsEmpty(speaker.MesmInstallationFolder);
        }

        [UnityTest]
        public IEnumerator MissingAudioSourceKeepsTheExplicitMesmSelection()
        {
            speaker.Engine = NeedleSpeakerEngine.MesmV59Hq;
            speaker.Output = null;
            LogAssert.Expect(LogType.Error, new Regex("Assign an Audio Source"));
            owner.SetActive(true);
            yield return null;
            Assert.AreEqual(NeedleSpeakerEngine.MesmV59Hq, speaker.ActiveEngine);
            Assert.IsFalse(speaker.IsReady);
            Assert.IsNull(speaker.LastClip);
        }

        [UnityTest]
        public IEnumerator MissingMesmInstallationNeverFallsBackToChotu()
        {
            speaker.Engine = NeedleSpeakerEngine.MesmV59Hq;
            string folder = Path.Combine(Path.GetDirectoryName(Application.dataPath), "needle-mesm-missing-" + System.Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Path.Combine(folder, "models"));
            Directory.CreateDirectory(Path.Combine(folder, "frontend"));
            speaker.MesmInstallationFolder = folder;
            speaker.ModelFolder = "no-such-chotu-fallback";
            string heard = null;
            int errors = 0;
            speaker.OnFailed.AddListener(reason => { heard = reason; errors++; });
            try
            {
                LogAssert.Expect(LogType.Error, new Regex("Missing pinned Mesm asset.*v59_hq.pdn5"));
                owner.SetActive(true);
                speaker.Say("Do not play this.");
                float start = Time.realtimeSinceStartup;
                while (heard == null && Time.realtimeSinceStartup - start < Timeout) yield return null;
                StringAssert.Contains("v59_hq.pdn5", heard);
                Assert.AreEqual(1, errors);
                Assert.AreEqual(NeedleSpeakerEngine.MesmV59Hq, speaker.ActiveEngine);
                Assert.IsFalse(speaker.IsReady);
                Assert.IsFalse(speaker.IsBusy);
                Assert.IsNull(speaker.LastClip);
            }
            finally
            {
                owner.SetActive(false);
                Directory.Delete(folder, true);
            }
        }

        [UnityTest]
        public IEnumerator WrongPinnedMesmBytesFailBeforeModelParsing()
        {
            string folder = Path.Combine(Path.GetDirectoryName(Application.dataPath), "needle-mesm-invalid-" + System.Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Path.Combine(folder, "models"));
            Directory.CreateDirectory(Path.Combine(folder, "frontend"));
            try
            {
                File.WriteAllBytes(Path.Combine(folder, "models/v59_hq.pdn5"), new byte[1056430]);
                speaker.Engine = NeedleSpeakerEngine.MesmV59Hq;
                speaker.MesmInstallationFolder = folder;
                LogAssert.Expect(LogType.Error, new Regex("Pinned Mesm asset SHA256 mismatch.*v59_hq.pdn5"));
                owner.SetActive(true);
                float start = Time.realtimeSinceStartup;
                while (speaker.Error == null && Time.realtimeSinceStartup - start < Timeout) yield return null;
                StringAssert.Contains("SHA256 mismatch", speaker.Error);
                Assert.IsFalse(speaker.IsReady);
                Assert.IsNull(speaker.LastClip);
            }
            finally
            {
                owner.SetActive(false);
                Directory.Delete(folder, true);
            }
        }

        [UnityTest]
        public IEnumerator PinnedMesmHqUsesTheAudioSourceAndCanStopAndReload()
        {
            string configured = System.Environment.GetEnvironmentVariable("NEEDLE_MESM_HQ");
            string root = PlayModeAssets.FromEnvOrRepo("NEEDLE_MESM_HQ", "ref/mesm/web/v5");
            if (!File.Exists(Path.Combine(root, "models/v59_hq.pdn5")) || !File.Exists(Path.Combine(root, "frontend/us_neon.plx3")))
            {
                const string message = "Pinned Mesm HQ model and PLX3 must be installed for this PlayMode gate.";
                if (!string.IsNullOrEmpty(configured) || System.Environment.GetEnvironmentVariable("NEEDLE_REQUIRE_MESM") == "1") Assert.Fail(message);
                Assert.Ignore(message);
            }
            speaker.Engine = NeedleSpeakerEngine.MesmV59Hq;
            speaker.MesmInstallationFolder = root;
            speaker.ModelFolder = "no-such-chotu-fallback";
            speaker.Voice = NeedleSpeakerVoice.Lewis;
            const string line = "The quick brown fox jumps over the lazy dog near the river bank.";
            speaker.SayOnStart = line;
            owner.SetActive(true);
            yield return WaitForLine(line);
            Assert.AreEqual(NeedleSpeakerEngine.MesmV59Hq, speaker.ActiveEngine);
            AudioClip clip = speaker.LastClip;
            Assert.AreSame(clip, speaker.Output.clip);
            Assert.AreEqual(24000, clip.frequency);
            Assert.AreEqual(100200, clip.samples);
            var samples = new float[clip.samples];
            Assert.IsTrue(clip.GetData(samples, 0));
            Assert.IsTrue(samples.All(sample => !float.IsNaN(sample) && !float.IsInfinity(sample)));
            Assert.Greater(samples.Max(), 0.01f);
            speaker.Engine = NeedleSpeakerEngine.Chotu;
            Assert.AreEqual(NeedleSpeakerEngine.MesmV59Hq, speaker.ActiveEngine);
            speaker.Stop();
            speaker.Say("Discard this line.");
            yield return null;
            speaker.Stop();
            owner.SetActive(false);
            Assert.IsNull(speaker.Output.clip);
            speaker.Engine = NeedleSpeakerEngine.MesmV59Hq;
            owner.SetActive(true);
            speaker.Say("The speaker is ready again.");
            yield return WaitForLine("The speaker is ready again.");
            Assert.IsNotNull(speaker.LastClip);
            Assert.AreSame(speaker.LastClip, speaker.Output.clip);
        }

        IEnumerator WaitForLine(string line)
        {
            float start = Time.realtimeSinceStartup;
            while (speaker.CurrentLine != line && speaker.Error == null && Time.realtimeSinceStartup - start < Timeout) yield return null;
            Assert.IsNull(speaker.Error);
            Assert.AreEqual(line, speaker.CurrentLine);
        }
    }
}
