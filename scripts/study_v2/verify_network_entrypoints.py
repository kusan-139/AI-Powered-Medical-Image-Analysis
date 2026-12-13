"""Replay the approved CLI and Flask smoke cases in disposable output storage."""
from contextlib import chdir
from pathlib import Path
import shutil
import tempfile

import torch

from common import ROOT, checkpoint, digest, read, run, token, write_json
from dashboard.app import create_app
from data.manifests import load_data
from finetune_networks import OUT
from integration import entry


if __name__=='__main__':
    torch.set_num_threads(2)
    client=create_app().test_client()
    evidence={}
    with tempfile.TemporaryDirectory(dir=OUT) as scratch,chdir(scratch):
        root=Path(scratch)
        shutil.copytree(ROOT/'models/saved',root/'models/saved')
        for task in ('brain','skin','pneumonia'):
            case=read(run(task)/'parity.json')[0]['row']
            row=load_data(task)['test']['rows'][case]
            observed=entry(task,ROOT/row['image_path'],root,client)
            assert observed==read(run(task)/'entry-points.json'), (task,observed)
            evidence[task]=dict(case=token(row['image_path']),checkpoint=digest(checkpoint(task)),**observed)
    write_json(OUT/'served-entrypoints.json',evidence)
