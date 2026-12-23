"""Offline integrity checks only. No imports from the research or model trees."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

def check(file, expected):
    with file.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise SystemExit(f'Hash mismatch for {file.name}: {actual}')
    print('OK', file.name)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', nargs='?', type=Path, help='Manually attached v1.3.1 ZIP')
    parser.add_argument('--coco', type=Path, help='COCO 2017 ZIP directory')
    parser.add_argument('--ev2', type=Path, help='Reconstructed EV2 directory')
    parser.add_argument('--cascade', type=Path, help='Study working directory')
    parser.add_argument('--shards', action='store_true', help='Check local shard file hashes only')
    opts = parser.parse_args()
    pins = json.loads(Path(__file__).with_name('inputs.json').read_text())
    if opts.release:
        check(opts.release, pins['base_sha256'])
        with ZipFile(opts.release) as release:
            for entry in release.read('SHA256SUMS.txt').decode().splitlines():
                expected, path = entry.split('  ', 1)
                if hashlib.sha256(release.read(path)).hexdigest() != expected:
                    raise SystemExit(f'Bad member: {path}')
    elif not any((opts.coco,opts.ev2,opts.cascade)):
        parser.error('Choose inputs to check')
    for root, group in [(opts.coco,'coco'),(opts.ev2,'ev2'),(opts.cascade,'cascade')]:
        if root:
            for name, expected in pins[group].items():
                check(root / name, expected)
    if opts.coco:
        if not (opts.coco/'train2017.zip').is_file():
            raise SystemExit('Missing train2017.zip')
        print('train2017.zip presence only. Use the reconstructed split hash for selected members.')
    if opts.shards:
        if not opts.ev2:
            parser.error('--shards requires --ev2')
        for family in ('RT','DINO'):
            for arm in ('SS','SX','XS','XX'):
                root = opts.ev2/'ExactReplay'/'large'/family/arm
                count = 0
                for start in range(0,1149017,2048):
                    path = root / f'{start:07d}'
                    info = json.loads(path.with_suffix('.json').read_text())
                    if (info['start'], info['stop']) != (start,min(start+2048,1149017)):
                        raise SystemExit(f'Invalid interval {family} {arm} {start}')
                    check(path.with_suffix('.bin'),info['sha256'])
                    count += 1
                print(f'{family} {arm}: {count} metadata pairs checked against local receipts')
    print('Only requested file checks completed. No inference, AP replay or result validation.')

if __name__ == '__main__':
    main()
