using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using Needle;

namespace Needle.Cli;

internal static class SpeechdMesm
{
    public const string Usage = "needle speechd [--dir <mesm-dir>] [--model <v59_hq.pdn5>] [--turbo <v59_turbo.pdn5>] [--lexicon <us_neon.plx3>] [--player auto|pw-play|paplay]";

    sealed class VoiceSlot
    {
        public string Name = "";
        public string Path = "";
        public MesmModel? Model;
        public MesmStream? Stream;
    }

    sealed class ModuleState : IDisposable
    {
        readonly object gate = new();
        readonly Plx3Lexicon lexicon;
        readonly List<VoiceSlot> voices;
        readonly string playerKind;
        readonly string playerExe;
        string activeVoice;
        int rate;
        int volume = 100;
        bool initSeen;
        string? multilineKind;
        bool quitPending;
        readonly List<string> dataLines = new();
        CancellationTokenSource? activeCts;
        Process? activePlayer;
        Thread? activeWorker;
        bool isPaused;
        bool shuttingDown;

        public ModuleState(Plx3Lexicon lexicon, List<VoiceSlot> voices, string playerKind, string playerExe)
        {
            this.lexicon = lexicon;
            this.voices = voices;
            this.playerKind = playerKind;
            this.playerExe = playerExe;
            activeVoice = voices[0].Name;
        }

        public void Reply(string line)
        {
            lock (gate)
            {
                Console.Out.Write(line);
                Console.Out.Write('\n');
                Console.Out.Flush();
            }
        }

        public void RunLoop()
        {
            string? line;
            while ((line = Console.In.ReadLine()) != null)
            {
                line = line.TrimEnd('\r');
                if (multilineKind != null)
                {
                    if (line == ".")
                    {
                        string kind = multilineKind;
                        multilineKind = null;
                        FinishMultiline(kind, dataLines);
                        dataLines.Clear();
                    }
                    else
                    {
                        dataLines.Add(line.StartsWith("..", StringComparison.Ordinal) ? line.Substring(1) : line);
                    }
                    continue;
                }

                if (line.Length == 0) continue;

                if (line == "INIT")
                {
                    EnsureVoice(activeVoice);
                    initSeen = true;
                    Reply("299-Mesm-TTS (Needle native) initialized.");
                    Reply("299 OK LOADED SUCCESSFULLY");
                    continue;
                }
                if (line == "STOP")
                {
                    CancelActive(false);
                    continue;
                }
                if (line == "PAUSE")
                {
                    CancelActive(true);
                    continue;
                }
                if (line == "QUIT")
                {
                    CancelActive(false);
                    quitPending = true;
                    Reply("210 OK QUIT");
                    return;
                }
                if (!initSeen)
                {
                    Reply("399 ERR CANT INIT MODULE");
                    continue;
                }

                if (line == "AUDIO")
                {
                    dataLines.Clear();
                    multilineKind = "AUDIO";
                    Reply("207 OK RECEIVING AUDIO SETTINGS");
                }
                else if (line == "LOGLEVEL")
                {
                    dataLines.Clear();
                    multilineKind = "LOGLEVEL";
                    Reply("207 OK RECEIVING LOGLEVEL SETTINGS");
                }
                else if (line == "SET")
                {
                    dataLines.Clear();
                    multilineKind = "SET";
                    Reply("203 OK RECEIVING SETTINGS");
                }
                else if (line == "LIST VOICES" || line.StartsWith("LIST VOICES ", StringComparison.Ordinal))
                {
                    foreach (var v in voices)
                        Reply($"200-{v.Name}\ten-US\tnone");
                    Reply("200 OK VOICE LIST SENT");
                }
                else if (line is "SPEAK" or "SOUND_ICON" or "CHAR" or "KEY")
                {
                    dataLines.Clear();
                    multilineKind = line;
                    Reply("202 OK RECEIVING MESSAGE");
                }
                else if (line == "DEBUG ON")
                {
                    Reply("200 OK DEBUGGING ON");
                }
                else if (line == "DEBUG OFF")
                {
                    Reply("200 OK DEBUGGING OFF");
                }
                else if (line == "DEBUG" || line.StartsWith("DEBUG ", StringComparison.Ordinal))
                {
                    string arg = line.Substring(5).Trim().ToUpperInvariant();
                    if (arg == "ON") Reply("200 OK DEBUGGING ON");
                    else if (arg == "OFF") Reply("200 OK DEBUGGING OFF");
                    else Reply("302 ERROR BAD SYNTAX");
                }
                else
                {
                    Reply("300 ERR UNKNOWN COMMAND");
                }
            }
            if (!quitPending) CancelActive(false);
        }

        void FinishMultiline(string kind, List<string> lines)
        {
            if (kind == "AUDIO")
            {
                Reply("203 OK AUDIO INITIALIZED");
                return;
            }
            if (kind == "LOGLEVEL")
            {
                Reply("203 OK LOGLEVEL SET");
                return;
            }
            if (kind == "SET")
            {
                ApplySettings(lines);
                Reply("203 OK SETTINGS RECEIVED");
                return;
            }
            string raw = string.Join("\n", lines);
            StartSpeak(kind, raw);
        }

        void ApplySettings(List<string> lines)
        {
            foreach (var line in lines)
            {
                int eq = line.IndexOf('=');
                if (eq <= 0) continue;
                string key = line.Substring(0, eq).Trim().ToLowerInvariant();
                string val = line.Substring(eq + 1).Trim();
                bool isNull = val.Length == 0 || val.Equals("NULL", StringComparison.OrdinalIgnoreCase);
                switch (key)
                {
                    case "rate":
                        if (!isNull && int.TryParse(val, NumberStyles.Integer, CultureInfo.InvariantCulture, out int r))
                            rate = Math.Clamp(r, -100, 100);
                        break;
                    case "volume":
                        if (!isNull && int.TryParse(val, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v))
                            volume = Math.Clamp(v, -100, 100);
                        break;
                    case "synthesis_voice":
                        if (!isNull)
                        {
                            foreach (var slot in voices)
                            {
                                if (slot.Name.Equals(val, StringComparison.OrdinalIgnoreCase))
                                {
                                    activeVoice = slot.Name;
                                    break;
                                }
                            }
                        }
                        break;
                }
            }
        }

        void CancelActive(bool paused)
        {
            CancellationTokenSource? cts;
            Process? proc;
            lock (gate)
            {
                isPaused = paused;
                cts = activeCts;
                proc = activePlayer;
            }
            if (cts != null)
            {
                try { cts.Cancel(); } catch { }
            }
            if (proc != null)
            {
                try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
            }
        }

        void StartSpeak(string kind, string raw)
        {
            string text = kind == "SOUND_ICON" ? "" : CleanSsml(raw);
            if (kind == "KEY") text = text.Replace('_', ' ');
            else if (kind == "CHAR")
            {
                if (raw == " ") text = "space";
                else if (raw == "\t") text = "tab";
                else if (raw == "\n") text = "newline";
            }
            string voiceName = activeVoice;
            float speed = Math.Clamp((float)Math.Pow(2.0, rate / 100.0), 0.5f, 2.0f);
            float gain = Math.Clamp((volume + 100) / 200f, 0f, 1f);
            for (;;)
            {
                Thread? previous;
                lock (gate)
                {
                    if (shuttingDown || activeCts != null)
                    {
                        Reply("301 ERROR CANT SPEAK");
                        return;
                    }
                    previous = activeWorker;
                    if (previous == null || !previous.IsAlive)
                    {
                        var cts = new CancellationTokenSource();
                        var worker = new Thread(() => RunSpeak(text, voiceName, speed, gain, cts)) { IsBackground = true };
                        isPaused = false;
                        activeCts = cts;
                        activeWorker = worker;
                        try
                        {
                            Reply("200 OK SPEAKING");
                            worker.Start();
                        }
                        catch
                        {
                            activeCts = null;
                            activeWorker = previous;
                            cts.Dispose();
                            throw;
                        }
                        return;
                    }
                }
                previous.Join();
            }
        }

        void RunSpeak(string text, string voiceName, float speed, float gain, CancellationTokenSource cts)
        {
            Process? player = null;
            bool stopped = false;
            try
            {
                Reply("701 BEGIN");
                if (string.IsNullOrWhiteSpace(text) || cts.IsCancellationRequested)
                {
                    stopped = cts.IsCancellationRequested;
                    return;
                }
                var slot = EnsureVoice(voiceName);
                var sentences = SplitSentences(text);
                var psi = new ProcessStartInfo
                {
                    FileName = playerExe,
                    UseShellExecute = false,
                    RedirectStandardInput = true,
                    RedirectStandardError = true,
                    RedirectStandardOutput = false,
                    CreateNoWindow = true,
                };
                if (playerKind == "pw-play")
                {
                    psi.ArgumentList.Add("--raw");
                    psi.ArgumentList.Add("--format");
                    psi.ArgumentList.Add("f32");
                    psi.ArgumentList.Add("--rate");
                    psi.ArgumentList.Add(MesmModel.SampleRate.ToString(CultureInfo.InvariantCulture));
                    psi.ArgumentList.Add("--channels");
                    psi.ArgumentList.Add("1");
                    psi.ArgumentList.Add("--media-role");
                    psi.ArgumentList.Add("Accessibility");
                    psi.ArgumentList.Add("--latency");
                    psi.ArgumentList.Add("30ms");
                    psi.ArgumentList.Add("-");
                }
                else
                {
                    psi.ArgumentList.Add("--raw");
                    psi.ArgumentList.Add("--format=float32le");
                    psi.ArgumentList.Add($"--rate={MesmModel.SampleRate}");
                    psi.ArgumentList.Add("--channels=1");
                }
                player = Process.Start(psi) ?? throw new IOException($"Failed to launch {playerExe}");
                lock (gate)
                {
                    if (cts.IsCancellationRequested)
                    {
                        try { player.Kill(entireProcessTree: true); } catch { }
                        stopped = true;
                    }
                    else
                    {
                        activePlayer = player;
                    }
                }
                if (!stopped)
                {
                    var stdin = player.StandardInput.BaseStream;
                    byte[] byteBuf = new byte[MesmModel.StepFrames * 300 * 4];
                    foreach (var sentence in sentences)
                    {
                        if (cts.IsCancellationRequested) { stopped = true; break; }
                        string phonemes;
                        lock (lexicon) phonemes = lexicon.Phonemize(sentence);
                        int[] ids = MesmTokenizer.Encode(phonemes);
                        if (ids.Length <= 2) continue;
                        lock (slot)
                        {
                            slot.Stream!.Stream(ids, pcm =>
                            {
                                if (cts.IsCancellationRequested) return;
                                int needBytes = pcm.Length * 4;
                                if (needBytes > byteBuf.Length) byteBuf = new byte[needBytes];
                                var dst = MemoryMarshal.Cast<byte, float>(byteBuf.AsSpan(0, needBytes));
                                for (int i = 0; i < pcm.Length; i++)
                                {
                                    float s = pcm[i] * gain;
                                    float a = Math.Abs(s);
                                    dst[i] = a <= 0.9f ? s : MathF.CopySign(0.9f + 0.1f * MathF.Tanh((a - 0.9f) / 0.1f), s);
                                }
                                stdin.Write(byteBuf, 0, needBytes);
                            }, speed, 1, cts.Token);
                        }
                    }
                    if (!cts.IsCancellationRequested)
                    {
                        stdin.Flush();
                        stdin.Close();
                        player.WaitForExit();
                    }
                    else stopped = true;
                }
            }
            catch (OperationCanceledException)
            {
                stopped = true;
            }
            catch (IOException)
            {
                stopped = true;
            }
            catch (Exception e)
            {
                Console.Error.WriteLine($"sd_mesm: {e.Message}");
                stopped = true;
            }
            finally
            {
                bool paused;
                lock (gate)
                {
                    paused = isPaused;
                    if (activePlayer == player) activePlayer = null;
                    if (activeCts == cts) activeCts = null;
                }
                if (player != null)
                {
                    try { if (!player.HasExited) player.Kill(entireProcessTree: true); } catch { }
                    player.Dispose();
                }
                cts.Dispose();
                Reply(stopped ? (paused ? "704 PAUSE" : "703 STOP") : "702 END");
            }
        }

        VoiceSlot EnsureVoice(string name)
        {
            VoiceSlot target = voices[0];
            foreach (var v in voices) if (v.Name == name) { target = v; break; }
            lock (target)
            {
                if (target.Model == null)
                {
                    target.Model = MesmModel.Load(target.Path);
                    target.Stream = new MesmStream(target.Model);
                }
            }
            return target;
        }

        public void Dispose()
        {
            Thread? worker;
            lock (gate)
            {
                if (shuttingDown) return;
                worker = activeWorker;
                if (worker == Thread.CurrentThread)
                    throw new InvalidOperationException("Cannot dispose the speech module from its active worker.");
                shuttingDown = true;
            }
            CancelActive(false);
            worker?.Join();
            foreach (var v in voices)
            {
                v.Stream?.Dispose();
                v.Model?.Dispose();
            }
        }
    }

    public static int Run(string[] options)
    {
        string? dir = Environment.GetEnvironmentVariable("MESM_DIR");
        string? modelPath = null;
        string? turboPath = null;
        string? lexPath = null;
        string playerChoice = Environment.GetEnvironmentVariable("MESM_PLAYER") ?? "auto";
        string defaultVoice = "Heart";
        for (int i = 0; i < options.Length; i++)
        {
            string Next() => i + 1 < options.Length ? options[++i] : throw new ArgumentException($"{options[i]} needs a value");
            if (i == 0 && !options[i].StartsWith("-", StringComparison.Ordinal) && File.Exists(options[i]))
            {
                ReadConfigDefaultVoice(options[i], ref defaultVoice);
                continue;
            }
            switch (options[i])
            {
                case "--dir": dir = Next(); break;
                case "--model": modelPath = Next(); break;
                case "--turbo": turboPath = Next(); break;
                case "--lexicon": lexPath = Next(); break;
                case "--player": playerChoice = Next(); break;
                default: throw new ArgumentException($"unknown option {options[i]}");
            }
        }
        if (string.IsNullOrWhiteSpace(dir))
        {
            string dataHome = Environment.GetEnvironmentVariable("XDG_DATA_HOME") ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".local", "share");
            dir = Path.Combine(dataHome, "mesm-tts");
        }
        modelPath ??= ResolveFile(dir, "web/v5/models/v59_hq.pdn5", "v59_hq.pdn5");
        turboPath ??= ResolveOptionalFile(dir, "web/v5/models/v59_turbo.pdn5", "v59_turbo.pdn5");
        lexPath ??= ResolveFile(dir, "web/v5/frontend/us_neon.plx3", "us_neon.plx3");

        var (playerKind, playerExe) = ResolvePlayer(playerChoice);
        var voices = new List<VoiceSlot>
        {
            new() { Name = "Heart", Path = modelPath },
        };
        if (turboPath != null)
            voices.Add(new() { Name = "Heart-Turbo", Path = turboPath });
        if (defaultVoice.Equals("Heart-Turbo", StringComparison.OrdinalIgnoreCase) && voices.Count > 1)
            (voices[0], voices[1]) = (voices[1], voices[0]);

        var lexicon = Plx3Lexicon.Load(lexPath);
        using var state = new ModuleState(lexicon, voices, playerKind, playerExe);
        state.RunLoop();
        return 0;
    }

    static void ReadConfigDefaultVoice(string path, ref string defaultVoice)
    {
        foreach (var line in File.ReadLines(path))
        {
            string trimmed = line.Trim();
            if (!trimmed.StartsWith("DefaultVoice", StringComparison.Ordinal)) continue;
            int q1 = trimmed.IndexOf('"');
            int q2 = q1 >= 0 ? trimmed.IndexOf('"', q1 + 1) : -1;
            if (q1 >= 0 && q2 > q1 + 1) defaultVoice = trimmed.Substring(q1 + 1, q2 - q1 - 1);
        }
    }

    static string ResolveFile(string dir, string rel1, string rel2)
    {
        string p1 = Path.Combine(dir, rel1);
        if (File.Exists(p1)) return p1;
        string p2 = Path.Combine(dir, rel2);
        if (File.Exists(p2)) return p2;
        throw new FileNotFoundException($"Missing {rel2} under {dir}.", p1);
    }

    static string? ResolveOptionalFile(string dir, string rel1, string rel2)
    {
        string p1 = Path.Combine(dir, rel1);
        if (File.Exists(p1)) return p1;
        string p2 = Path.Combine(dir, rel2);
        return File.Exists(p2) ? p2 : null;
    }

    static (string Kind, string Exe) ResolvePlayer(string choice)
    {
        if (choice == "pw-play") return ("pw-play", FindOnPath("pw-play") ?? "pw-play");
        if (choice == "paplay") return ("paplay", FindOnPath("paplay") ?? "paplay");
        string? pw = FindOnPath("pw-play");
        if (pw != null) return ("pw-play", pw);
        string? pa = FindOnPath("paplay");
        if (pa != null) return ("paplay", pa);
        throw new FileNotFoundException("Neither pw-play nor paplay was found in PATH.");
    }

    static string? FindOnPath(string name)
    {
        if (File.Exists(name)) return name;
        string? pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (pathEnv == null) return null;
        foreach (var dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            string candidate = Path.Combine(dir, name);
            if (File.Exists(candidate)) return candidate;
        }
        return null;
    }

    static string CleanSsml(string input)
    {
        var sb = new StringBuilder(input.Length);
        bool inTag = false;
        for (int i = 0; i < input.Length; i++)
        {
            char c = input[i];
            if (c == '<') { inTag = true; continue; }
            if (c == '>' && inTag) { inTag = false; sb.Append(' '); continue; }
            if (!inTag) sb.Append(c);
        }
        return sb.ToString()
            .Replace("&lt;", "<")
            .Replace("&gt;", ">")
            .Replace("&quot;", "\"")
            .Replace("&apos;", "'")
            .Replace("&amp;", "&")
            .Trim();
    }

    static List<string> SplitSentences(string text)
    {
        var parts = new List<string>();
        int start = 0;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (c is '.' or '!' or '?' or '\n' && (i + 1 == text.Length || char.IsWhiteSpace(text[i + 1])))
            {
                string s = text.Substring(start, i - start + 1).Trim();
                if (s.Length > 0) parts.Add(s);
                start = i + 1;
            }
        }
        if (start < text.Length)
        {
            string tail = text.Substring(start).Trim();
            if (tail.Length > 0) parts.Add(tail);
        }
        return parts;
    }
}
