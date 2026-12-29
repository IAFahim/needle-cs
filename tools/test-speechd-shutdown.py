#!/usr/bin/env python3
"""Linux Speech Dispatcher shutdown regression with a silent private player.

Use tools/fetch-mesm-v59.sh for the pinned HQ model. Supply the official
us_neon.plx3 from the same Mesm revision ddaed5ab13f595e2913afa1915325c9ee3c14ed0.
Pass SHA256 identities of the exact compiled Release CLI and its adjacent guarded
Needle.Inference.dll. The test verifies both assets and both assemblies.

Usage: python3 tools/test-speechd-shutdown.py DOTNET CLI_DLL CLI_SHA CORE_DLL_SHA HQ_PDN5 PLX3
"""
import hashlib
import os
import pathlib
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time

HQ = "f8656f9cb331e641b0867854de3d38ec9430eacf8bfb1eac69e36dfc7bc28c89"
PLX = "282215a2c8dff0bdabe12c454a40026a3fb2d620d7a3e1725cf02366fda174d3"

def exact(path, expected):
    path = pathlib.Path(path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise RuntimeError(f"identity mismatch: {path.name}: {digest}")
    print("SHA256", path.name, digest)
    return str(path)

def run(mode, dotnet, cli, model, lexicon):
    with tempfile.TemporaryDirectory(prefix="needle-speechd-private-") as temp:
        directory = pathlib.Path(temp)
        stub = directory / "pw-play"
        marker = directory / "first-pcm"
        stub.write_text("""#!/usr/bin/env python3
import os
import pathlib
import time
if os.read(0, 1):
    pathlib.Path(os.environ["NEEDLE_PRIVATE_PCM_MARKER"]).write_text("first byte")
    time.sleep(20)
""")
        stub.chmod(0o700)
        env = os.environ.copy()
        env["PATH"] = str(directory) + os.pathsep + env.get("PATH", "")
        env["NEEDLE_PRIVATE_PCM_MARKER"] = str(marker)
        proc = subprocess.Popen(
            [dotnet, cli, "speechd", "--dir", str(directory),
             "--model", model, "--lexicon", lexicon, "--player", "pw-play"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env, start_new_session=True)
        lines = []
        errors = []
        outq = queue.Queue()

        def read_out():
            for line in proc.stdout:
                line = line.rstrip("\r\n")
                lines.append(line)
                outq.put(line)
            outq.put(None)

        def read_err():
            for line in proc.stderr:
                errors.append(line.rstrip("\r\n"))

        stdout = threading.Thread(target=read_out, daemon=True)
        stderr = threading.Thread(target=read_err, daemon=True)
        stdout.start()
        stderr.start()

        def wait_line(wanted, seconds=30):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                try:
                    value = outq.get(timeout=max(0.01, deadline - time.monotonic()))
                except queue.Empty:
                    break
                if value is None:
                    raise RuntimeError("CLI exited before " + wanted)
                if value == wanted:
                    return
            raise TimeoutError("missing protocol reply " + wanted)

        def send(text):
            proc.stdin.write(text)
            proc.stdin.flush()

        try:
            send("INIT\n")
            wait_line("299 OK LOADED SUCCESSFULLY")
            send("SPEAK\n")
            wait_line("202 OK RECEIVING MESSAGE")
            send(("This is a private speech shutdown test. " * 20).strip() + "\n.\n")
            wait_line("200 OK SPEAKING")
            wait_line("701 BEGIN")
            deadline = time.monotonic() + 30
            while not marker.exists():
                if proc.poll() is not None:
                    raise RuntimeError("CLI exited before real PCM reached private stub")
                if time.monotonic() >= deadline:
                    raise TimeoutError("no PCM in private player stub")
                time.sleep(0.01)
            if mode == "QUIT":
                send("QUIT\n")
                wait_line("210 OK QUIT")
            proc.stdin.close()
            code = proc.wait(timeout=30)
            stdout.join(timeout=5)
            stderr.join(timeout=5)
            if stdout.is_alive() or stderr.is_alive():
                raise RuntimeError("output readers did not drain")
            if code != 0 or "703 STOP" not in lines or (mode == "QUIT" and "210 OK QUIT" not in lines):
                raise RuntimeError(f"graceful {mode} failed exit={code} output={lines!r} errors={errors!r}")
            print("PASS", mode, "actual PCM marker, exit0, STOP", lines)
        finally:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)

if len(sys.argv) != 7:
    raise SystemExit("usage: tools/test-speechd-shutdown.py DOTNET CLI_DLL CLI_SHA CORE_DLL_SHA HQ_PDN5 PLX3")
dotnet, cli, cli_sha, guarded_sha, model, lexicon = sys.argv[1:]
cli = exact(cli, cli_sha)
exact(pathlib.Path(cli).with_name("Needle.Inference.dll"), guarded_sha)
model = exact(model, HQ)
lexicon = exact(lexicon, PLX)
for mode in ("QUIT", "EOF"):
    run(mode, dotnet, cli, model, lexicon)
