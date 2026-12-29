# Speech Dispatcher Integration (Linux / Firefox TTS)

On Linux desktops where `speech-dispatcher` has no installed synthesis backend, Firefox Read Aloud and `spd-say` fall back to the dummy audio recording (`"This is a dummy output module..."`).

This folder provides a persistent user-space Speech Dispatcher output module backed by Apache-2.0 [mesmertech/mesm-tts](https://huggingface.co/mesmertech/mesm-tts) weights (downloaded dynamically at install time, never committed to this repo), streaming 24 kHz mono `f32le` PCM to `pw-play` with automatic `paplay` fallback.

## Native C# Mode (`needle speechd`, recommended)

No Node.js runtime needed. Uses Needle-CS's NativeAOT binary (`Avx512Bw` / `AvxVnni` / `Avx2` / `Neon` / `Scalar`) with `Heart` (`v59_hq.pdn5`), `Heart-Turbo` (`v59_turbo.pdn5`), and the standalone `us_neon.plx3` lexicon (~2.2 MB total weights):

```bash
bash tools/speechd/install.sh --native
```

## Node.js Mode (`sd_mesm.mjs`, 11 voices)

Supports `Heart`, `Heart-Turbo`, and the 9 Phonon voices (`Hadley`, `Everly`, `Wren`, `Miles`, `Trevor`, `Bryony`, `Maeve`, `Edwin`, `Hugh`, ~57 MB total weights) with PLX3 out-of-vocabulary fallback:

```bash
bash tools/speechd/install.sh --node
```

## Environment Variables

- `MESM_DIR`: Override the weight directory (default: `${XDG_DATA_HOME:-~/.local/share}/mesm-tts`).
- `MESM_PLAYER`: Force `pw-play` or `paplay` (default: `auto`, prefers `pw-play` then `paplay`).

## Verification

```bash
spd-say -O
spd-say -L
spd-say "Mesm TTS is working."
```
