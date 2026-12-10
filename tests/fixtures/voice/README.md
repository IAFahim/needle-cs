# Synthetic audio for the Cactus wrapper smoke

The author synthesized both clips locally from the literal text below. They contain no microphone recordings or user audio. The checked-in fixture bytes are the test inputs; version differences in Flite or the WAV writer can change the bytes.

Generator observed: FFmpeg `7.1.5-0+deb13u1` on Linux x86-64, with the `flite` source and the `kal16` voice. The linked Flite core and voice libraries resolve to `libflite.so.2.2` and `libflite_cmu_us_kal16.so.2.2` on that machine.

Run from a separate directory:

```bash
ffmpeg -nostdin -hide_banner -loglevel error -f lavfi \
  -i 'flite=text=Please open the window:voice=kal16' \
  -ac 1 -ar 16000 -codec:a pcm_s16le -bitexact open-window.wav
ffmpeg -nostdin -hide_banner -loglevel error -f lavfi \
  -i 'flite=text=This is the test:voice=kal16' \
  -ac 1 -ar 16000 -codec:a pcm_s16le -bitexact the-test.wav
sha256sum open-window.wav the-test.wav
```

| Fixture | SHA-256 |
|---|---|
| `open-window.wav` | `d1bd5978ecfe16f018f2a335b941949bd4335403da5e51e39b283979f0c08237` |
| `the-test.wav` | `705b9a5229acf6a111ff27f02d5c36374497783e10ef559a286b5d0cd5929c61` |

Both are mono, 16 kHz PCM16. The silence control is generated in memory by the smoke; no third audio file is needed.
