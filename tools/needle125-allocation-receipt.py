import hashlib
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

expected = 'a25db67b5437fe5f1a7540b7296223c5fd2c60adb8e9d31180e3c64c67d0d2df'
target = 'Needle.Tests.SpeechTests.PolyphaseResamplingMatchesTheDirectWindowedSinc'

def inspect(path, arm):
    root = ElementTree.parse(path / (arm + '.trx'))
    results = root.findall('.//{*}UnitTestResult')
    names = sorted(row.attrib['testName'] for row in results)
    if len(names) != 121 or hashlib.sha256(('\n'.join(names) + '\n').encode()).hexdigest() != expected:
        raise ValueError('historical test inventory mismatch')
    row = next(row for row in results if row.get('testName') == target)
    if any(r.get('outcome') != 'Passed' for r in results if r is not row):
        raise ValueError('unrelated test failure or skipped test')
    code = int((path / (arm + '.exit')).read_text())
    outcome = row.get('outcome')
    if outcome == 'Passed' and code == 0:
        total = 0
    elif outcome == 'Failed' and code == 1:
        message = row.findtext('.//{*}Message', '')
        stack = row.findtext('.//{*}StackTrace', '')
        hit = re.fullmatch(r'Assert.Equal\(\) Failure: Values differ\s+Expected:\s*0\s+Actual:\s*([1-9]\d*)\s*', message)
        line = 492 if arm == 'raw' else 499
        origin = rf'(?m)^[ \t]*at {re.escape(target)}\(\) in .*[/\\]SpeechTests\.cs:line {line}[ \t\r]*$'
        if not hit or not re.search(origin, stack):
            raise ValueError('target did not fail at the allocation assertion')
        total = int(hit[1])
    else:
        raise ValueError('shard exit and target outcome disagree')
    receipt = dict(arm=arm, target=outcome, allocated_bytes=total, shard_exit=code, test_count=len(names))
    if arm == 'probe':
        split = (path / 'split.csv').read_text()
        if not re.fullmatch(r'\d+,\d+,\d+,[01]', split):
            raise ValueError('missing or malformed split')
        measured, rebuild, outside, builds = map(int, split.split(','))
        if measured != total or rebuild + outside != total or bool(builds) != bool(rebuild):
            raise ValueError('split does not reconcile to the original zero-byte assertion')
        receipt.update(rebuild_bytes=rebuild, outside_bytes=outside, rebuild_count=builds)
    return receipt

if __name__ == '__main__':
    receipts = []
    for arm in ('raw', 'probe'):
        try:
            receipts.append(inspect(Path(sys.argv[1]), arm))
        except (OSError, KeyError, ValueError, ElementTree.ParseError) as e:
            receipts.append(dict(arm=arm, error=str(e)))
    print(json.dumps(receipts, indent=2))
    sys.exit(int(any(r.get('target') != 'Passed' for r in receipts)))
