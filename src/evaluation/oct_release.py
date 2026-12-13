"""Content-addressed review and fail-closed publication for the OCT research model."""
import argparse
import json
import math
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile

from data.manifests import CLASSES, ROOT, VERSION, digest, load_manifest_audit, write_json


def completed_status(run):
    status = json.loads((run / 'status.json').read_text())
    history = json.loads((run / 'history.json').read_text())
    if (status.get('status') != 'validation early stopping' or not history
            or status['last_complete_epoch'] != history[-1]['epoch']
            or not 1 <= status['best_epoch'] <= len(history)
            or status['best_metric'] != history[status['best_epoch']-1]['val_metric']):
        raise ValueError('Full OCT validation early stopping is required')
    return status


def passes(report):
    names = CLASSES['oct']
    matrix = report['confusion_matrix']
    normalized = report['row_normalized_confusion_matrix']
    if report['class_names'] != names or len(matrix) != len(names) or len(normalized) != len(names):
        return False
    count = 0
    for i, name in enumerate(names):
        row = matrix[i]
        if len(row) != len(names) or any(type(n) is not int or n < 0 for n in row):
            return False
        support = sum(row)
        metrics = report['per_class'][name]
        interval = metrics['recall_interval']
        if (not support or metrics['support'] != support or row[i] / support < .80
                or not math.isclose(metrics['recall'],row[i]/support)
                or not all(0 <= metrics[k] <= 1 for k in ('precision','f1'))
                or not 0 <= interval['lower'] <= interval['upper'] <= 1 or interval['groups'] < 1
                or len(normalized[i]) != len(row)
                or any(not math.isclose(f,n/support) for f,n in zip(normalized[i],row))):
            return False
        count += support
    raw, cal = report['raw']['calibration'], report['calibration']
    for metrics in (raw,cal):
        bins=metrics['reliability_bins']
        if len(bins)!=10:
            return False
        error=0.
        for i,b in enumerate(bins):
            n=b.get('count')
            if (type(n) is not int or n<0 or b.get('lower') is None or b.get('upper') is None
                    or not math.isclose(b['lower'],i/10) or not math.isclose(b['upper'],(i+1)/10)):
                return False
            if n:
                confidence,accuracy=b.get('mean_probability'),b.get('accuracy')
                if (confidence is None or accuracy is None or not 0<=accuracy<=1
                        or not i/10-1e-12<=confidence<=(i+1)/10+1e-12):
                    return False
                error+=n*abs(confidence-accuracy)
        if not math.isclose(error/count,metrics['ece_10_equal_width_top_label'],abs_tol=1e-12):
            return False
    return (count == report['n_samples'] and report['training_status']['status'] == 'validation early stopping'
            and all(sum(b['count'] for b in m['reliability_bins']) == count for m in (raw,cal))
            and all(0 <= cal[k] <= raw[k] and math.isfinite(raw[k]) for k in ('nll', 'brier_multiclass_sum'))
            and 0 <= cal['ece_10_equal_width_top_label'] <= .05)


def reviewed_report(path, metadata=None):
    """Used by CLI prediction, dashboard availability and dashboard report retrieval."""
    path = Path(path)
    try:
        meta = metadata if metadata is not None else json.loads((path.parent/'oct_model.json').read_text())
        report_path = ROOT/'outputs/reports'/f"oct_eval_{meta['report_sha256']}.json"
        if meta['report_sha256'] != digest(report_path):
            raise ValueError('Reviewed report fingerprint mismatch')
        report = json.loads(report_path.read_text())
        if (meta['pipeline_version'] != VERSION or report['pipeline_version'] != VERSION or report['task'] != 'oct'
                or meta['review_decision'] != 'approved' or report['checkpoint_sha256'] != digest(path)
                or report['checkpoint_sha256'] != meta['checkpoint_sha256']
                or report['manifest_sha256'] != meta['manifest_sha256']
                or meta['manifest_sha256'] != load_manifest_audit('oct')['sha256'] or not passes(report)):
            raise ValueError('OCT release does not match the reviewed artifacts and criteria')
        return report
    except (OSError, KeyError, TypeError, IndexError, ValueError) as exc:
        raise ValueError('Matching approved OCT checkpoint and evaluation report required') from exc


def publish(reviewed_sha256):
    from training.trainer import run_directory
    run = run_directory('oct')
    status = completed_status(run)
    stage = run/'evaluation.json'
    report = json.loads(stage.read_text())
    candidate = run/'candidate.pt'
    if (digest(stage) != reviewed_sha256 or report['checkpoint_sha256'] != digest(candidate)
            or report['training_status'] != status or report['source_checkpoint_sha256'] != digest(run/'best.pt')
            or report['calibration_sha256'] != digest(run/'calibration.json')
            or report['reliability_sha256'] != digest(run/'reliability.png')
            or report['policy_sha256'] != digest(run/'test_policy_v1.json')
            or report['manifest_sha256'] != load_manifest_audit('oct')['sha256'] or not passes(report)):
        raise ValueError('Reviewed OCT artifacts or operating criteria differ')
    def install(source, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            temp = Path(handle.name)
        try:
            copyfile(source, temp)
            if digest(temp) != digest(source):
                raise ValueError('Copy verification failed')
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    destination = ROOT/'models/saved/oct_best.pt'
    report_path = ROOT/'outputs/reports'/f'oct_eval_{reviewed_sha256}.json'
    install(stage, report_path)
    install(candidate, destination)
    meta = dict(pipeline_version=VERSION, checkpoint_sha256=report['checkpoint_sha256'],
                manifest_sha256=report['manifest_sha256'], report_sha256=reviewed_sha256,
                report=str(report_path), review_decision='approved', backbone=report['backbone'],
                best_val_metric=status['best_metric'], training_status=status['status'])
    reviewed_report(destination, meta)
    write_json(destination.with_name('oct_model.json'), meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approve-report-sha256', required=True)
    publish(parser.parse_args().approve_report_sha256)
