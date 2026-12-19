import hashlib
import json
import os
import sys

import numpy as np
import onnxruntime as ort

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref = os.environ.get("NEEDLE_REF_DIR", os.path.join(root, "ref"))
chotu = os.path.join(ref, "chotu")
out = os.path.join(ref, "golden", "tts")

CASES = [
    ("af_heart", None, 8, 8, "ðə vˈYs ju ɑɹ hˈɪɹɪŋ ɹˈIt nˈW fˈɪts ɪnsˈId zˈɪɹO pˈYnt nˈIn sˈɛvən mˈɛɡəbˌIts."),
    ("am_michael", None, 8, 8, "ˌɪt ɹˈʌnz ˌɔn ɐ sˈɪŋɡᵊl sˌipˌijˈu kˈɔɹ, fˈæstəɹ ðən ɹˈiᵊl tˈIm, ænd ɪt stɹˈimz ˈɔdiO wˌIl ðə tˈɛkst ɪz stˈɪl əɹˈIvɪŋ."),
    ("bf_emma", None, 8, 8, "ɡˈʊd ˈiːvnɪŋ fɹɒm lˈʌndən, ðə wˈɛðə ɪz ɹˈɑːðə ɡɹˈA."),
    ("af_bella", "am_fenrir", 4, 2, "hˌW ɑɹ ju dˈuɪŋ tədˈA? ˌIm fˈIn, θˈæŋk ju!"),
    ("bm_lewis", None, 64, 0, "ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmps ˌOvəɹ ðə lˈAzi dˈɔɡ."),
]


def main():
    sess = ort.InferenceSession(os.path.join(chotu, "chotu_tts_v0_3_fp32.onnx"), providers=["CPUExecutionProvider"])
    vocab = json.load(open(os.path.join(chotu, "vocab.json"), encoding="utf-8"))
    fixed = {"phoneme_chunk", "voice_vec", "commit_len"}
    names = [i.name for i in sess.get_inputs() if i.name not in fixed]
    model_sha = hashlib.sha256(open(os.path.join(chotu, "chotu_tts_v0_3_fp32.onnx"), "rb").read()).hexdigest()
    os.makedirs(out, exist_ok=True)
    for index, (voice, blend, chunk, lookahead, ipa) in enumerate(CASES):
        v = np.fromfile(os.path.join(chotu, "voices", voice + ".bin"), dtype=np.float32).reshape(1, 224)
        if blend:
            v = 0.5 * v + 0.5 * np.fromfile(os.path.join(chotu, "voices", blend + ".bin"), dtype=np.float32).reshape(1, 224)
        ids = [0] + [vocab[c] for c in ipa if c in vocab] + [0]
        states = {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], dtype=np.int64 if "int64" in i.type else np.float32)
                  for i in sess.get_inputs() if i.name not in fixed}
        audio = []
        steps = []
        pos = 0
        while pos < len(ids):
            commit = min(chunk, len(ids) - pos)
            window = ids[pos:min(len(ids), pos + commit + lookahead)]
            result = sess.run(None, {"phoneme_chunk": np.array([window], np.int64), "voice_vec": v.astype(np.float32),
                                     "commit_len": np.array([commit], np.int64), **states})
            states = dict(zip(names, result[1:]))
            audio.append(result[0].reshape(-1))
            steps.append(int(result[0].size))
            pos += commit
        audio = np.concatenate(audio).astype(np.float32)
        case = os.path.join(out, f"case{index}")
        os.makedirs(case, exist_ok=True)
        audio.tofile(os.path.join(case, "audio.f32"))
        v.astype(np.float32).tofile(os.path.join(case, "voice.f32"))
        json.dump({"voice": voice, "blend": blend, "chunk": chunk, "lookahead": lookahead, "ipa": ipa, "ids": ids, "step_samples": steps,
                   "final_phase": float(states["phase_state"][0]), "final_noise_pos": int(states["noise_pos"][0])},
                  open(os.path.join(case, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"case{index}: {voice}{'+' + blend if blend else ''} chunk {chunk}/{lookahead}, {len(ids)} ids, {audio.size / 24000:.2f} s")
    json.dump({"model_sha256": model_sha, "onnxruntime": ort.__version__, "cases": len(CASES)}, open(os.path.join(out, "golden.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
