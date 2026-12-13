"""Copy or split the multipart comparison checkpoint for a source checkout."""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from inference.comparison import roster


def pack(destination):
    size = 40 * 1024**2
    for task in ('pneumonia','skin','brain'):
        for entry in roster(task):
            if not entry.get('parts'):
                continue
            source = ROOT/entry['checkpoint']
            if source.is_file():
                data = source.read_bytes()
            else:
                data = b''.join((ROOT/part).read_bytes() for part in entry['parts'])
            if (hashlib.sha256(data).hexdigest() != entry['sha256'] or
                    (len(data)+size-1)//size != len(entry['parts'])):
                raise ValueError('Source weights differ from comparison manifest')
            for i, part in enumerate(entry['parts']):
                target = destination/part
                target.parent.mkdir(parents=True,exist_ok=True)
                chunk = data[i*size:(i+1)*size]
                if target.exists():
                    if target.read_bytes() != chunk:
                        raise ValueError(f'Conflicting checkpoint part {part}')
                else:
                    with target.open('xb') as output:
                        output.write(chunk)
                print(part,len(chunk))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    pack(parser.parse_args().destination)
