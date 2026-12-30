import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";

console.log = (...args) => console.error(...args);
console.info = (...args) => console.error(...args);
console.debug = (...args) => console.error(...args);

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_DATA_DIR = path.join(
  process.env.XDG_DATA_HOME || path.join(os.homedir(), ".local", "share"),
  "mesm-tts"
);
const BASE_DIR = process.env.MESM_DIR || (fs.existsSync(path.join(SCRIPT_DIR, "voices.json")) ? SCRIPT_DIR : DEFAULT_DATA_DIR);
const VOICES_META = JSON.parse(fs.readFileSync(path.join(BASE_DIR, "voices.json"), "utf8"));
const SAMPLE_RATE = 24000;

function findExe(name) {
  const res = spawnSync("which", [name], { encoding: "utf8" });
  if (res.status === 0 && res.stdout.trim()) return res.stdout.trim().split("\n")[0];
  return null;
}

function resolvePlayer() {
  const requested = process.env.MESM_PLAYER || "auto";
  if (requested === "pw-play") {
    return { kind: "pw-play", exe: findExe("pw-play") || "/usr/bin/pw-play" };
  }
  if (requested === "paplay") {
    return { kind: "paplay", exe: findExe("paplay") || "/usr/bin/paplay" };
  }
  const pw = fs.existsSync("/usr/bin/pw-play") ? "/usr/bin/pw-play" : findExe("pw-play");
  if (pw) return { kind: "pw-play", exe: pw };
  const pa = fs.existsSync("/usr/bin/paplay") ? "/usr/bin/paplay" : findExe("paplay");
  if (pa) return { kind: "paplay", exe: pa };
  throw new Error("Neither pw-play nor paplay was found in PATH.");
}

const PLAYER = resolvePlayer();

let debugEnabled = false;
function dbg(...args) {
  if (debugEnabled) console.error("[sd_mesm]", ...args);
}

function reply(line) {
  process.stdout.write(line + "\n");
}

let configDefaultVoice = "Heart";
const configPath = process.argv[2];
if (configPath && fs.existsSync(configPath)) {
  try {
    const cfgText = fs.readFileSync(configPath, "utf8");
    const m = cfgText.match(/^\s*DefaultVoice\s+"([^"]+)"/m);
    if (m && m[1]) configDefaultVoice = m[1].trim();
  } catch (err) {
    console.error("[sd_mesm] failed reading config:", err?.message || err);
  }
}

const VOICE_LIST = [
  { name: "Heart", id: "heart", lang: "en-US", kind: "v5", modelKey: "v59_hq" },
  { name: "Heart-Turbo", id: "heart", lang: "en-US", kind: "v5", modelKey: "v59_turbo" },
  { name: "Hadley", id: "hadley", lang: "en-US", kind: "pv" },
  { name: "Everly", id: "everly", lang: "en-US", kind: "pv" },
  { name: "Wren", id: "wren", lang: "en-US", kind: "pv" },
  { name: "Miles", id: "miles", lang: "en-US", kind: "pv" },
  { name: "Trevor", id: "trevor", lang: "en-US", kind: "pv" },
  { name: "Bryony", id: "bryony", lang: "en-GB", kind: "pv" },
  { name: "Maeve", id: "maeve", lang: "en-GB", kind: "pv" },
  { name: "Edwin", id: "edwin", lang: "en-GB", kind: "pv" },
  { name: "Hugh", id: "hugh", lang: "en-GB", kind: "pv" },
].map((v) => {
  const meta = VOICES_META.voices?.[v.id] || {};
  return {
    ...v,
    gainDb: typeof meta.gain_db === "number" ? meta.gain_db : 0,
    join: meta.join ?? null,
  };
});

const VOICE_BY_LOWER = new Map(VOICE_LIST.map((v) => [v.name.toLowerCase(), v]));
const engineCache = new Map();
let heartTts = null;
let v5ModulePromise = null;
let pvModulePromise = null;
let relaxedSupported = false;

async function getV5Module() {
  if (!v5ModulePromise) {
    v5ModulePromise = import(pathToFileURL(path.join(BASE_DIR, "web/v5/paradee.mjs")).href);
  }
  return v5ModulePromise;
}

async function getPvModule() {
  if (!pvModulePromise) {
    pvModulePromise = import(pathToFileURL(path.join(BASE_DIR, "web/pv/pv.mjs")).href);
  }
  return pvModulePromise;
}

async function getVoiceEngine(voice) {
  const cached = engineCache.get(voice.name);
  if (cached) return cached;

  const promise = (async () => {
    if (voice.kind === "v5") {
      const { loadParadee, relaxedSimdSupported } = await getV5Module();
      relaxedSupported = relaxedSimdSupported();
      const tts = await loadParadee({
        model: voice.modelKey,
        int8: true,
        relaxed: relaxedSupported,
        warmup: true,
      });
      dbg(`loaded ${voice.name}: ${tts.info.engine} ${tts.info.build} in ${tts.info.load_ms}ms`);
      return tts;
    }

    const { loadParadee, relaxedSimdSupported } = await getPvModule();
    const relaxed = relaxedSimdSupported();
    const modelPath = path.join(BASE_DIR, "web/voices", `${voice.id}.pdn`);
    const modelBytes = new Uint8Array(fs.readFileSync(modelPath));
    const baseHref = pathToFileURL(path.join(BASE_DIR, "web/v2") + path.sep).href;
    const wasmPath = path.join(BASE_DIR, "web/pv/engine", relaxed ? "pdn_r.wasm" : "pdn.wasm");
    const tts = await loadParadee({
      model: modelBytes,
      base: baseHref,
      wasm: wasmPath,
      relaxed,
      lexicon: "full",
      join: voice.join,
      espeak: async () => ({
        phonemize: async (t) => (await heartTts.phonemize(t)),
      }),
    });
    dbg(`loaded ${voice.name}: ${tts.info.runtime} ${tts.info.build} in ${tts.info.load_ms?.toFixed?.(1) ?? "?"}ms`);
    return tts;
  })();

  engineCache.set(voice.name, promise);
  try {
    return await promise;
  } catch (err) {
    engineCache.delete(voice.name);
    throw err;
  }
}

const settings = {
  rate: 0,
  volume: 100,
  pitch: 0,
  pitch_range: 0,
  voice: null,
  synthesis_voice: null,
  language: null,
  punctuation_mode: null,
  spelling_mode: null,
  cap_let_recogn: null,
};

function isBritish(lang) {
  if (!lang) return false;
  const norm = lang.toLowerCase().replace("_", "-");
  return norm === "en-gb" || norm.startsWith("en-gb-") || norm === "en-uk";
}

function resolveVoice() {
  if (settings.synthesis_voice) {
    const exact = VOICE_BY_LOWER.get(settings.synthesis_voice.toLowerCase());
    if (exact) return exact;
  }

  const gb = isBritish(settings.language);
  const sym = settings.voice ? settings.voice.toUpperCase() : null;
  if (sym) {
    const mapped = {
      MALE1: gb ? "Edwin" : "Miles",
      MALE2: gb ? "Hugh" : "Trevor",
      MALE3: "Edwin",
      FEMALE1: gb ? "Bryony" : "Heart",
      FEMALE2: gb ? "Maeve" : "Hadley",
      FEMALE3: "Everly",
      CHILD_MALE: gb ? "Hugh" : "Trevor",
      CHILD_FEMALE: gb ? "Maeve" : "Wren",
    }[sym];
    if (mapped && VOICE_BY_LOWER.has(mapped.toLowerCase())) {
      return VOICE_BY_LOWER.get(mapped.toLowerCase());
    }
  }

  if (gb) return VOICE_BY_LOWER.get("bryony");
  return VOICE_BY_LOWER.get(configDefaultVoice.toLowerCase()) || VOICE_LIST[0];
}

function decodeEntities(text) {
  return text.replace(/&(#x[0-9a-fA-F]+|#\d+|amp|lt|gt|quot|apos);/g, (m, ent) => {
    switch (ent) {
      case "amp": return "&";
      case "lt": return "<";
      case "gt": return ">";
      case "quot": return '"';
      case "apos": return "'";
      default: {
        try {
          const code = ent.startsWith("#x")
            ? parseInt(ent.slice(2), 16)
            : parseInt(ent.slice(1), 10);
          if (Number.isFinite(code) && code >= 0 && code <= 0x10ffff) {
            return String.fromCodePoint(code);
          }
        } catch {
        }
        return m;
      }
    }
  });
}

function cleanText(mode, rawLines) {
  if (mode === "SOUND_ICON") return "";
  let text = rawLines.join("\n");
  text = text.replace(/<[^>]*>/g, " ");
  text = decodeEntities(text);
  if (mode === "KEY") {
    text = text.replace(/_/g, " ");
  } else if (mode === "CHAR") {
    const raw = rawLines.join("");
    if (raw === " ") return "space";
    if (raw === "\t") return "tab";
    if (raw === "\n") return "newline";
  }
  return text.replace(/\s+/g, " ").trim();
}

function applyGainAndLimit(samples, gain) {
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i] * gain;
    const a = Math.abs(s);
    out[i] = a <= 0.9 ? s : Math.sign(s) * (0.9 + 0.1 * Math.tanh((a - 0.9) / 0.1));
  }
  return out;
}

function writeChunk(proc, job, buf) {
  return new Promise((resolve) => {
    if (job.cancelled || proc.exitCode !== null || proc.killed || !proc.stdin || proc.stdin.destroyed) {
      resolve(false);
      return;
    }

    let settled = false;
    const done = (ok) => {
      if (settled) return;
      settled = true;
      proc.stdin.off("drain", onDrain);
      proc.stdin.off("error", onDone);
      proc.off("close", onDone);
      job.onCancel = null;
      resolve(ok);
    };
    const onDrain = () => done(true);
    const onDone = () => done(false);

    job.onCancel = () => done(false);
    proc.stdin.once("drain", onDrain);
    proc.stdin.once("error", onDone);
    proc.once("close", onDone);

    let accepted = false;
    try {
      accepted = proc.stdin.write(buf);
    } catch {
      done(false);
      return;
    }
    if (accepted) done(true);
  });
}

let activeJob = null;

function cancelActiveJob(reason) {
  const job = activeJob;
  if (!job || job.cancelled) return;
  job.cancelled = true;
  job.cancelReason = reason;
  if (job.onCancel) {
    try { job.onCancel(); } catch {}
  }
  if (job.proc && job.proc.exitCode === null) {
    try { job.proc.kill("SIGKILL"); } catch {}
  }
}

function createJob() {
  return { cancelled: false, cancelReason: null, proc: null, onCancel: null };
}

function playerArgs() {
  if (PLAYER.kind === "pw-play") {
    return [
      "--raw",
      "--format", "f32",
      "--rate", String(SAMPLE_RATE),
      "--channels", "1",
      "--media-role", "Accessibility",
      "--latency", "30ms",
      "-",
    ];
  }
  return [
    "--raw",
    "--format=float32le",
    `--rate=${SAMPLE_RATE}`,
    "--channels=1",
  ];
}

async function runSpeakJob(job, mode, rawLines) {
  let proc = null;
  let emittedEnd = false;
  try {
    reply("701 BEGIN");
    if (mode === "SOUND_ICON") return;
    const text = cleanText(mode, rawLines);
    if (!text || job.cancelled) return;

    const voice = resolveVoice();
    const engine = await getVoiceEngine(voice);
    if (job.cancelled) return;

    const speed = Math.max(0.5, Math.min(2.0, Math.pow(2, settings.rate / 100)));
    const volScale = Math.max(0, Math.min(1, (settings.volume + 100) / 200));
    const gain = Math.pow(10, voice.gainDb / 20) * volScale;

    dbg(`speak (${voice.name}, ${PLAYER.kind}, speed=${speed.toFixed(2)}, vol=${volScale.toFixed(2)}): ${text.slice(0, 80)}`);

    proc = spawn(PLAYER.exe, playerArgs(), { stdio: ["pipe", "ignore", "pipe"] });
    job.proc = proc;

    const procClosed = new Promise((resolve) => {
      proc.once("close", (code, signal) => {
        if (code !== 0 && !job.cancelled) dbg(`${PLAYER.kind} exited code=${code} signal=${signal}`);
        resolve();
      });
      proc.once("error", (err) => {
        console.error(`[sd_mesm] ${PLAYER.kind} error:`, err?.message || err);
        resolve();
      });
    });

    proc.stdin.on("error", (err) => {
      if (!job.cancelled) dbg(`${PLAYER.kind} stdin error:`, err?.message || err);
    });
    proc.stderr.on("data", (chunk) => {
      const msg = chunk.toString("utf8").trim();
      if (msg && !job.cancelled) dbg(`${PLAYER.kind}:`, msg);
    });

    if (job.cancelled) {
      try { proc.kill("SIGKILL"); } catch {}
      await procClosed;
      return;
    }

    for await (const chunk of engine.stream(text, { speed })) {
      if (job.cancelled) break;
      if (!chunk || chunk.length === 0) continue;
      const limited = applyGainAndLimit(chunk, gain);
      const buf = Buffer.from(limited.buffer, limited.byteOffset, limited.byteLength);
      if (job.cancelled) break;
      const ok = await writeChunk(proc, job, buf);
      if (!ok || job.cancelled) break;
    }

    if (job.cancelled) {
      try { proc.kill("SIGKILL"); } catch {}
    } else if (proc.stdin && !proc.stdin.destroyed) {
      try { proc.stdin.end(); } catch {}
    }
    await procClosed;
  } catch (err) {
    if (!job.cancelled) console.error("[sd_mesm] synthesis error:", err?.stack || err);
    if (proc && proc.exitCode === null) {
      try { proc.kill("SIGKILL"); } catch {}
    }
  } finally {
    if (activeJob === job) activeJob = null;
    if (!emittedEnd) {
      emittedEnd = true;
      if (job.cancelReason === "STOP") reply("703 STOP");
      else if (job.cancelReason === "PAUSE") reply("704 PAUSE");
      else reply("702 END");
    }
  }
}

function handleListVoices(argsText) {
  const parts = argsText.trim() ? argsText.trim().split(/\s+/) : [];
  const langFilter = parts[0] && parts[0] !== "NULL" && parts[0] !== "*"
    ? parts[0].toLowerCase().replace("_", "-")
    : null;
  const variantFilter = parts[1] && parts[1] !== "NULL" && parts[1] !== "*"
    ? parts[1].toLowerCase()
    : null;

  for (const v of VOICE_LIST) {
    const vl = v.lang.toLowerCase();
    if (langFilter && vl !== langFilter && !vl.startsWith(langFilter + "-") && !langFilter.startsWith(vl.split("-")[0] + "-") && vl.split("-")[0] !== langFilter) {
      continue;
    }
    if (variantFilter && variantFilter !== "none") continue;
    reply(`200-${v.name}\t${v.lang}\tnone`);
  }
  reply("200 OK VOICE LIST SENT");
}

function applySettings(lines) {
  for (const line of lines) {
    const eq = line.indexOf("=");
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    const val = line.slice(eq + 1).trim();
    const isNull = val === "" || val === "NULL";
    switch (key) {
      case "rate":
      case "volume":
      case "pitch":
      case "pitch_range": {
        if (!isNull) {
          const n = parseInt(val, 10);
          if (Number.isFinite(n)) settings[key] = n;
        }
        break;
      }
      case "voice":
      case "synthesis_voice":
      case "language":
      case "punctuation_mode":
      case "spelling_mode":
      case "cap_let_recogn": {
        settings[key] = isNull ? null : val;
        break;
      }
      default:
        break;
    }
  }
}

let initialized = false;
let stdinBuffer = "";
let multiline = null;
let commandQueue = Promise.resolve();
let exiting = false;

function enqueue(fn) {
  commandQueue = commandQueue.then(fn).catch((err) => {
    console.error("[sd_mesm] command error:", err?.stack || err);
  });
}

function finishMultiline(kind, lines) {
  if (kind === "AUDIO") {
    reply("203 OK AUDIO INITIALIZED");
    return;
  }
  if (kind === "LOGLEVEL") {
    reply("203 OK LOGLEVEL SET");
    return;
  }
  if (kind === "SET") {
    applySettings(lines);
    reply("203 OK SETTINGS RECEIVED");
    return;
  }
  if (kind === "SPEAK" || kind === "CHAR" || kind === "KEY" || kind === "SOUND_ICON") {
    if (activeJob) {
      reply("301 ERROR CANT SPEAK");
      return;
    }
    const job = createJob();
    activeJob = job;
    reply("200 OK SPEAKING");
    void runSpeakJob(job, kind, lines);
  }
}

async function processCommandLine(line) {
  if (exiting) return;
  if (multiline) {
    if (line === ".") {
      const { kind, lines } = multiline;
      multiline = null;
      finishMultiline(kind, lines);
    } else {
      multiline.lines.push(line.startsWith("..") ? line.slice(1) : line);
    }
    return;
  }
  if (line === "") return;

  if (line === "INIT") {
    try {
      heartTts = await getVoiceEngine(VOICE_LIST[0]);
      initialized = true;
      reply("299-Mesm-TTS v5.9 initialized successfully.");
      reply("299 OK LOADED SUCCESSFULLY");
    } catch (err) {
      const msg = String(err?.message || err).replace(/[\r\n]+/g, " ");
      console.error("[sd_mesm] INIT failed:", err?.stack || err);
      reply(`399-${msg}`);
      reply("399 ERR CANT INIT MODULE");
      process.exit(1);
    }
    return;
  }
  if (!initialized) {
    reply("399 ERR CANT INIT MODULE");
    return;
  }
  if (line === "AUDIO") {
    multiline = { kind: "AUDIO", lines: [] };
    reply("207 OK RECEIVING AUDIO SETTINGS");
    return;
  }
  if (line === "LOGLEVEL") {
    multiline = { kind: "LOGLEVEL", lines: [] };
    reply("207 OK RECEIVING LOGLEVEL SETTINGS");
    return;
  }
  if (line === "SET") {
    multiline = { kind: "SET", lines: [] };
    reply("203 OK RECEIVING SETTINGS");
    return;
  }
  if (line === "LIST VOICES" || line.startsWith("LIST VOICES ")) {
    handleListVoices(line.slice("LIST VOICES".length));
    return;
  }
  if (line === "SPEAK" || line === "CHAR" || line === "KEY" || line === "SOUND_ICON") {
    multiline = { kind: line, lines: [] };
    reply("202 OK RECEIVING MESSAGE");
    return;
  }
  if (line === "DEBUG ON") {
    debugEnabled = true;
    reply("200 OK DEBUGGING ON");
    return;
  }
  if (line === "DEBUG OFF") {
    debugEnabled = false;
    reply("200 OK DEBUGGING OFF");
    return;
  }
  if (line === "DEBUG" || line.startsWith("DEBUG ")) {
    const arg = line.slice(5).trim().toUpperCase();
    if (arg === "ON") {
      debugEnabled = true;
      reply("200 OK DEBUGGING ON");
    } else if (arg === "OFF") {
      debugEnabled = false;
      reply("200 OK DEBUGGING OFF");
    } else {
      reply("302 ERROR BAD SYNTAX");
    }
    return;
  }
  reply("300 ERR UNKNOWN COMMAND");
}

let inDataBlock = false;
let initSeen = false;

function onLine(rawLine) {
  const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
  if (inDataBlock) {
    if (line === ".") inDataBlock = false;
    enqueue(() => processCommandLine(line));
    return;
  }
  if (line === "STOP") {
    cancelActiveJob("STOP");
    return;
  }
  if (line === "PAUSE") {
    cancelActiveJob("PAUSE");
    return;
  }
  if (line === "QUIT") {
    cancelActiveJob("STOP");
    enqueue(() => {
      exiting = true;
      cancelActiveJob("STOP");
      reply("210 OK QUIT");
      process.exit(0);
    });
    return;
  }
  if (line === "INIT") {
    initSeen = true;
  } else if (
    initSeen &&
    (line === "AUDIO" ||
      line === "LOGLEVEL" ||
      line === "SET" ||
      line === "SPEAK" ||
      line === "CHAR" ||
      line === "KEY" ||
      line === "SOUND_ICON")
  ) {
    inDataBlock = true;
  }
  enqueue(() => processCommandLine(line));
}

process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => {
  stdinBuffer += chunk;
  let nl;
  while ((nl = stdinBuffer.indexOf("\n")) >= 0) {
    const line = stdinBuffer.slice(0, nl);
    stdinBuffer = stdinBuffer.slice(nl + 1);
    onLine(line);
  }
});
process.stdin.on("end", () => {
  if (stdinBuffer.length > 0) {
    onLine(stdinBuffer);
    stdinBuffer = "";
  }
  enqueue(() => {
    if (!exiting) {
      cancelActiveJob("STOP");
      process.exit(0);
    }
  });
});
process.on("SIGTERM", () => {
  cancelActiveJob("STOP");
  process.exit(0);
});
process.on("SIGINT", () => {
  cancelActiveJob("STOP");
  process.exit(0);
});
