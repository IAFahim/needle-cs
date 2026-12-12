import json
from math import isfinite
import sys
from pathlib import Path

def check(receipt):
    if receipt.get('schema') != 'needle.unity-gamepath-submit-wake/1':
        raise ValueError('wrong diagnostic schema')
    for key, expected in {'threads': 4, 'rounds': 5, 'failed': 0, 'main_thread_alloc_bytes': 0}.items():
        if type(receipt.get(key)) is not int or receipt[key] != expected:
            raise ValueError('bad ' + key)
    rows = receipt.get('asks')
    if not isinstance(rows, list) or len(rows) != 40:
        raise ValueError('expected exactly 40 diagnostic asks')
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or type(row.get('index')) is not int or row['index'] != index:
            raise ValueError(f'wrong index at row {index}')
        for key in ('enqueue_us', 'wake_us', 'successful_poll_us'):
            v = row.get(key)
            if type(v) not in (int, float) or not isfinite(v) or v < 0:
                raise ValueError(f'invalid {key} at row {index}')
    return rows

def main():
    receipt = json.loads(Path(sys.argv[1]).read_text())
    rows = check(receipt)
    planted = dict(receipt, asks=rows[:31] + rows[32:])
    try:
        check(planted)
    except ValueError as failure:
        if str(failure) != 'expected exactly 40 diagnostic asks':
            raise
    else:
        raise ValueError('planted omission escaped validation')
    print('PASS: 40 ordered triplets; planted removal of ask 31 rejected')

if __name__ == '__main__':
    main()
