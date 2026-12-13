"""Check the existing publication paths and training provenance for the four-task study."""
import argparse
from contextlib import chdir
from pathlib import Path
import platform
import shutil
import sys
import tempfile

import torch

from balanced_train import ARMS,OUT
from common import ROOT,TASKS,checkpoint,digest,read,run,token,write_json
from dashboard.app import create_app
from data.manifests import load_data
from integration import entry


def paths():
    torch.set_num_threads(2)
    app=create_app().test_client()
    evidence={}
    with tempfile.TemporaryDirectory(dir=OUT) as scratch,chdir(scratch):
        root=Path(scratch)
        shutil.copytree(ROOT/'models/saved',root/'models/saved')
        for task in TASKS:
            case=read(run(task)/'parity.json')[0]['row']
            row=load_data(task)['test']['rows'][case]
            observed=entry(task,ROOT/row['image_path'],root,app)
            assert observed==read(run(task)/'entry-points.json')
            evidence[task]=dict(id=token(row['image_path']),source=digest(checkpoint(task)),**observed)
    write_json(OUT/'approved-paths.json',evidence)


def integrity():
    hashes={}
    for task in TASKS:
        archive=read(run(task)/'frozen.json')['sha256']
        for rel,expected in archive.items():
            if rel not in hashes:
                hashes[rel]=digest(ROOT/rel)
            assert hashes[rel]==expected,rel
        folder=OUT/task
        meta=read(folder/'training.json')
        assert meta['base']==digest(checkpoint(task))
        assert meta['source']==digest(Path(__file__).with_name('balanced_train.py'))
        assert meta['protocol']==digest(OUT/'PROTOCOL.md')
        frozen=read(folder/'frozen.json')
        for arm in frozen:
            p=read(folder/arm/'policy.json')
            assert digest(folder/arm/'policy.json')==frozen[arm]
            assert p['evaluation']==digest(OUT/'evaluator-sources'/(p['evaluation']+'.py'))
            if arm in ARMS:
                assert digest(folder/arm/'weights.pt')==p['weights']==meta[arm]['weights']
    evidence=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),pytorch=str(torch.__version__),
                  cuda=torch.version.cuda,device=torch.cuda.get_device_name(),disk_free=shutil.disk_usage(OUT).free,
                  archive_hashes=hashes,study_hashes={p.relative_to(ROOT).as_posix():digest(p) for p in OUT.rglob('*')
                  if p.is_file() and p.name not in ('integrity.json','verification.log')})
    write_json(OUT/'integrity.json',evidence)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('check',choices=['paths','integrity'])
    args=parser.parse_args()
    (paths if args.check=='paths' else integrity)()
