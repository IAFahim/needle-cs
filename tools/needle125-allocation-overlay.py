import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1])

def load(path, blob):
    target = root / path
    data = target.read_bytes()
    data = data.replace(b'\r\n', b'\n')
    if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != blob:
        raise SystemExit(f'Unexpected Git blob: {path}')
    return target, data.decode()

def replace(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f'Ambiguous anchor: {old!r}')
    return text.replace(old, new)

wav_path, wav = load('src/Needle/Wav.cs', 'c7fa09a0f5df6c31b8d44722b5562c202836af98')
test_path, test = load('tests/Needle.Tests/SpeechTests.cs', '9111d7f153c56dc38b06bce0bcaf28add3bd68f5')
wav = replace(wav, '    public const int SampleRate = 16000;', '''    public const int SampleRate = 16000;
    [ThreadStatic] internal static long DiagnosticBuildBytes;
    [ThreadStatic] internal static int DiagnosticBuilds;''')
wav = replace(wav, '            var common = Gcd(from, to);', '''            var rebuildBefore = GC.GetAllocatedBytesForCurrentThread();
            var common = Gcd(from, to);''')
wav = replace(wav, '            return built;', '''            DiagnosticBuildBytes += GC.GetAllocatedBytesForCurrentThread() - rebuildBefore;
            DiagnosticBuilds++;
            return built;''')
old = '''        var before = GC.GetAllocatedBytesForCurrentThread();
        Wav.Resample(pcm, 48000, Wav.SampleRate, resampled);
        Assert.Equal(0, GC.GetAllocatedBytesForCurrentThread() - before);'''
new = '''        var marker = Environment.GetEnvironmentVariable("NEEDLE125_SPLIT_PATH") ?? throw new InvalidOperationException("Missing diagnostic path");
        var priorBytes = Wav.DiagnosticBuildBytes;
        var priorBuilds = Wav.DiagnosticBuilds;
        var before = GC.GetAllocatedBytesForCurrentThread();
        Wav.Resample(pcm, 48000, Wav.SampleRate, resampled);
        var total = GC.GetAllocatedBytesForCurrentThread() - before;
        var rebuild = Wav.DiagnosticBuildBytes - priorBytes;
        var builds = Wav.DiagnosticBuilds - priorBuilds;
        File.WriteAllText(marker, FormattableString.Invariant($"{total},{rebuild},{total - rebuild},{builds}"));
        Assert.Equal(0, total);'''
test = replace(test, old, new)
wav_path.write_bytes(wav.encode())
test_path.write_bytes(test.encode())
