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

        IEnumerator WaitForLine(string line)
        {
            float start = Time.realtimeSinceStartup;
            while (speaker.CurrentLine != line && speaker.Error == null && Time.realtimeSinceStartup - start < Timeout) yield return null;
            Assert.IsNull(speaker.Error);
            Assert.AreEqual(line, speaker.CurrentLine);
        }
    }
}
