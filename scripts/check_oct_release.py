"""Exercise the real CLI and Flask routes with one eligible OCT research image."""
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dashboard.app import create_app
from data.manifests import ROOT, digest, load_data, write_json
from preprocessing.preprocess import decode, validate_image


def upload(client,path):
    return client.post('/api/predict',data={'task':'oct','file':(io.BytesIO(path.read_bytes()),path.name)})


def main(output=None):
    for index,row in enumerate(load_data('oct')['test']['rows']):
        path = ROOT/row['image_path']
        try:
            validate_image(decode(path),'oct',quality=True)
        except ValueError:
            continue
        break
    else:
        raise ValueError('No eligible OCT research image')
    client = create_app().test_client()
    published = client.get('/api/models').get_json()['oct']['trained']
    env = {**os.environ,'PYTHONIOENCODING':'utf-8'}
    cli = subprocess.run([sys.executable,'main.py','--mode','predict','--task','oct','--image',str(path)],
                         cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf8')
    api = upload(client,path)
    report = client.get('/api/evaluate/oct')
    if published:
        assert cli.returncode == 0, cli.stderr
        assert api.status_code == report.status_code == 200
        match = re.search(r'^\s*Class\s*:\s*(\w+)\s*$',cli.stdout,re.MULTILINE)
        assert match and match[1] == api.get_json()['class']
    else:
        assert cli.returncode != 0 and api.status_code == 503 and report.status_code == 404
    result = dict(image=row['image_path'],image_sha256=digest(path),published=published,
                  cli_exit=cli.returncode,cli_output=(cli.stdout+cli.stderr)[-600:],
                  dashboard_status=api.status_code,report_status=report.status_code,
                  dashboard_class=api.get_json().get('class'), dashboard_error=api.get_json().get('error'))
    from training.trainer import run_directory
    run = run_directory('oct')
    if (run/'evaluation.json').is_file():
        import numpy as np
        import torch
        from evaluation.validated_metrics import probabilities
        from models.checkpoint import load_model
        from preprocessing.preprocess import transform
        staged = json.loads((run/'evaluation.json').read_text())
        assert staged['checkpoint_sha256'] == digest(run/'candidate.pt')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model,cfg = load_model('oct',run/'candidate.pt',device)
        with torch.inference_mode():
            x = transform(decode(path),'oct',cfg['input_size'])['image'][None].to(device)
            logits = model(x).float().cpu().numpy()
        scores = probabilities(logits,cfg['calibration']['temperature'])[0]
        with np.load(run/'test_predictions.npz') as predictions:
            np.testing.assert_allclose(scores,predictions['calibrated_probabilities'][index],atol=1e-5,rtol=1e-4)
        result['offline_staged_class'] = cfg['class_names'][scores.argmax()]
        result['staged_report_sha256'] = digest(run/'evaluation.json')
    if published:
        # Isolated directory exercises revoked artifacts without disrupting the live release.
        from evaluation import oct_release
        from shutil import copyfile
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            isolated = root/'models/saved'
            isolated.mkdir(parents=True)
            for name in ('oct_best.pt','oct_model.json'):
                copyfile(ROOT/'models/saved'/name,isolated/name)
            with patch('dashboard.app.MODEL_DIR',isolated),patch.object(oct_release,'ROOT',root):
                result['missing_report_status'] = upload(client,path).status_code
                assert result['missing_report_status'] == 503
                metadata = json.loads((isolated/'oct_model.json').read_text())
                filename = f"oct_eval_{metadata['report_sha256']}.json"
                target = root/'outputs/reports'/filename
                target.parent.mkdir(parents=True)
                copyfile(ROOT/'outputs/reports'/filename,target)
                with (isolated/'oct_best.pt').open('ab') as checkpoint:
                    checkpoint.write(b'mismatch fixture')
                result['mismatched_checkpoint_status'] = upload(client,path).status_code
                assert result['mismatched_checkpoint_status'] == 503
    write_json(output or ROOT/'outputs/research-v1/oct_inference_check.json',result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    main(parser.parse_args().output)
