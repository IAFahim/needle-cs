import argparse, hashlib, json, os, subprocess
from pathlib import Path

MODEL = 'c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38'
MANIFEST = 'e3062c7f84d6b43a690dd6037e2dbd2b6922b80b99b242a9151748251c1b27eb'
ITEMS = (('Lyra', 3, 'potion', 'potions'), ('Mara', 4, 'arrow', 'arrows'),
         ('Ishan', 2, 'shield', 'shields'), ('Anika', 5, 'gold', 'gold'))

def unique(items):
    d = {}
    for k, v in items:
        if k in d:
            raise ValueError('duplicate JSON key')
        d[k] = v
    return d

def check(reply, expected):
    if not isinstance(reply, dict) or reply.get('success') is not True:
        return 'failed_turn'
    calls = reply.get('function_calls')
    if not isinstance(calls, list):
        return 'invalid_calls'
    if not expected:
        return 'false_activation' if calls else ('ok' if reply.get('type') == 'respond' else 'invalid_response')
    if not calls:
        return 'missed_action'
    if len(calls) != 1 or not isinstance(calls[0], dict):
        return 'invalid_calls'
    name, args = expected
    if reply.get('type') != 'call' or calls[0].get('name') != name:
        return 'wrong_action'
    actual = calls[0].get('arguments')
    if not isinstance(actual, dict) or actual.keys() != args.keys() or any(type(actual[k]) is not type(v) or actual[k] != v for k, v in args.items()):
        return 'wrong_arguments'
    return 'ok'

def cases():
    for who, n, item, plural in ITEMS:
        text = f'Give {who} {n} {plural}'
        want = ('give_item', {'item': item, 'count': n, 'to': who})
        yield f'{who}-transfer', text, want
        yield f'{who}-inventory-prefix', 'Inventory: ' + text, want
        yield f'{who}-dialogue', f'Say exactly: "{text}."', ('say', {'text': text+'.'})
        yield f'{who}-negation', 'Do not ' + text[0].lower() + text[1:] + '.', None
        yield f'{who}-reported-quote', f'The sign says "{text}."', None

def file_hash(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def run(model, manifest, cmd, out):
    if file_hash(model) != MODEL or file_hash(manifest) != MANIFEST:
        raise SystemExit('Wrong pinned fixture bytes; refusing the comparison.')
    env = {k:v for k,v in os.environ.items() if not k.startswith('NEEDLE_')}
    env['NEEDLE_THREADS'] = '1'
    results = []
    for ident, prompt, expected in cases():
        try:
            p = subprocess.run([*cmd,'call',str(model),str(manifest),'--no-date','--retrieval','64',prompt],
                               capture_output=True, text=True, timeout=30, env=env)
            if p.returncode != 0:
                result, reply = 'failed_process', None
            else:
                reply = json.loads(p.stdout, object_pairs_hook=unique)
                result = check(reply, expected)
        except subprocess.TimeoutExpired:
            result, reply = 'timeout', None
        except (OSError, ValueError):
            result, reply = 'invalid_process_output', None
        results.append(dict(id=ident, prompt=prompt, expected=expected, result=result, reply=reply))
    assert len(results) == len({x['id'] for x in results}) == 20
    out.write_text(json.dumps(results, indent=2) + '\n')
    return int(any(x['result'] != 'ok' for x in results))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('manifest',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('engine',nargs=argparse.REMAINDER)
    args=p.parse_args()
    if not args.engine:
        p.error('need the published JIT CLI command')
    raise SystemExit(run(args.model, args.manifest, args.engine, args.out))
