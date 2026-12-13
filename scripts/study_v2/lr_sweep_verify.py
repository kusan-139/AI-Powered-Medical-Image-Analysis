"""Verify selected snapshots, paired baseline replay, and approved CLI/Flask behavior."""
import argparse
from contextlib import chdir
from pathlib import Path
import platform
import shutil
import sys
import tempfile

import numpy as np
import torch

from lr_sweep_train import LAST,OUT,RATES
from common import ROOT,TASKS,checkpoint,digest,manifest,read,run,token,write_json
from dashboard.app import create_app
from data.manifests import load_data
from evaluate_networks import aligned
from integration import entry


def verify_entry():
    torch.set_num_threads(2)
    app=create_app().test_client()
    evidence={}
    with tempfile.TemporaryDirectory(dir=OUT) as scratch,chdir(scratch):
        root=Path(scratch)
        shutil.copytree(ROOT/'models/saved',root/'models/saved')
        for task in TASKS:
            row=load_data(task)['test']['rows'][read(run(task)/'parity.json')[0]['row']]
            obs=entry(task,ROOT/row['image_path'],root,app)
            assert obs==read(run(task)/'entry-points.json')
            evidence[task]=dict(id=token(row['image_path']),weights=digest(checkpoint(task)),**obs)
    write_json(OUT/'entrypoints.json',evidence)


def verify_results():
    evidence={}
    for task in TASKS:
        folder=OUT/task
        s=read(folder/'selection.json')
        assert s['script']==digest(Path(__file__).with_name('lr_sweep_train.py'))
        assert digest(ROOT/s['initial'])==s['initial_sha256'] and digest(manifest(task))==s['manifest']
        assert s['protocol']==digest(OUT/'PROTOCOL.md')
        for k in RATES:
            assert s['trials'][k]['weights']==digest(folder/k/'weights.pt')
        p=read(folder/'policy.json')
        frozen=read(folder/'frozen.json')
        assert digest(folder/'policy.json')==frozen['policy_sha256'] and digest(folder/'selection.json')==frozen['selection']
        assert p['evaluator']==digest(Path(__file__).with_name('lr_sweep_eval.py'))
        assert p['tuned_weights']==s['trials'][s['selected']]['weights']==frozen['weights']
        if task=='brain':
            prior=read(LAST/task/'scans.json')['served']
            this=read(folder/'historical/scans.json')['start']
            assert sorted(prior,key=lambda r:r['scan'])==sorted(this,key=lambda r:r['scan'])
            num=len(this)
        else:
            with np.load(folder/'historical.npz') as d:
                old=aligned(LAST/task/'paired.csv',d['id'],d['y'])
                flag={'skin':'four','oct':'control','pneumonia':'served'}[task]
                np.testing.assert_array_equal([int(r[flag]) for r in old],d['start_flags'])
                np.testing.assert_array_equal([int(r[flag+'_class']) for r in old],d['start_p'].argmax(1))
                num=len(old)
        evidence[task]=dict(start=s['initial_sha256'],selected=s['selected'],selected_weights=p['tuned_weights'],
                            verified_start_records=num,frozen_sha256=digest(folder/'frozen.json'))
    write_json(OUT/'verification.json',dict(tasks=evidence,python=sys.version,torch=str(torch.__version__),device=torch.cuda.get_device_name(),
               platform=platform.platform(),cuda=torch.version.cuda,files={p.relative_to(OUT).as_posix():digest(p) for p in OUT.rglob('*')
               if p.is_file() and p.name not in ('verification.log','verification.json')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=['paths','results'])
    (verify_entry if parser.parse_args().part=='paths' else verify_results)()
