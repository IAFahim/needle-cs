import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

target = 'Needle.Tests.SpeechTests.PolyphaseResamplingMatchesTheDirectWindowedSinc'
order = ('1-stock', '2-merged', '3-merged', '4-stock')

def inspect(path, run):
    try:
        root = ElementTree.parse(path / (run + '.trx'))
        rows = [v for v in root.findall('.//{*}UnitTestResult')
                if v.get('testName') == target]
        if len(rows) != 1 or rows[0].get('outcome') not in ('Passed', 'Failed'):
            raise ValueError('missing or ambiguous exact resampling result')
        row = rows[0]
        message = row.findtext('.//{*}Message', '')
        hit = re.search(r'Expected:\s*0\s+Actual:\s*(\d+)', message)
        amount = int(hit[1]) if hit and row.get('outcome') == 'Failed' else None
        if amount == 0:
            amount = None
        code = int((path / (run + '.exit')).read_text())
        return dict(run=run, target=row.get('outcome'), allocated_bytes=amount, shard_exit=code)
    except (OSError, ValueError, ElementTree.ParseError) as e:
        return dict(run=run, error=str(e))

if __name__ == '__main__':
    runs = [inspect(Path(sys.argv[1]), run) for run in order]
    print(json.dumps(runs, indent=2))
    sys.exit(int(any(r.get('target') != 'Passed' or r.get('shard_exit') != 0 for r in runs)))
