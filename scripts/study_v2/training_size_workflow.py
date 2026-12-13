"""Build an isolated four-task study and atomically activate its offline manifest."""
import os
from uuid import uuid4

from common import ROOT, csv_out, digest, read, write_json
from training_size import OUT as ARCHIVE, TASKS, train
from training_size_eval import run_eval
from training_size_policy import ACTIVE, decide
from training_size_report import pair_statistics


def write_tables(output, tasks):
    group_types = dict(brain='patient',skin='HAM10000 lesion / duplicate group',
                       pneumonia='filename / duplicate proxy',oct='filename / duplicate proxy')
    csv_out(output/'membership-counts.csv',
            (dict(task=task,role=role,group_type=group_types[task],**counts)
             for task,entry in tasks.items() for role,counts in entry['counts'].items()))
    csv_out(output/'winner-paired-intervals.csv',
            (row for entry in tasks.values() for comparison in entry['historical_comparisons'].values()
             for row in comparison['paired_intervals']))


def main():
    output = ACTIVE.parent/'runs'/uuid4().hex
    output.mkdir(parents=True)
    # The older records predate explicit configuration metadata. Only import them
    # through the reviewed compatibility version of this trainer.
    import training_size
    caches = ([ARCHIVE] if digest(training_size.__file__) ==
              '7d22270129b72863a5c0c8294d543a4b2c129558d1f9a156b7db2ac7657fc5a7' else [])
    if ACTIVE.is_file():
        previous = ROOT/read(ACTIVE)['run']
        caches.insert(0,previous)
    tasks = {}
    for task in TASKS:
        folder = output/task
        train(task,output,caches)
        # selection.json pins the winner before calibration and replay.
        run_eval(task,output)
        entry = decide(task,folder)
        winner = entry['validation_winner']['arm']
        measures = read(folder/'historical.json')['arms']
        entry['historical_comparisons'] = {}
        for comparator in ('start','n1024'):
            intervals, changes = pair_statistics(task,folder,comparator,winner)
            entry['historical_comparisons'][comparator] = dict(reference=measures[comparator],winner=measures[winner],
                                                                paired_intervals=intervals,case_changes=changes)
        write_json(folder/'decision.json',entry)
        tasks[task] = entry
        print(task,'validation:',winner,'effective:',entry['effective']['arm'],entry['status'],flush=True)
    write_tables(output,tasks)
    manifest = dict(version=1,run=output.relative_to(ROOT).as_posix(),protocol_sha256=digest(ARCHIVE/'PROTOCOL.md'),
                    evidence='single-seed historical replay',tasks=tasks)
    write_json(output/'decisions.json',manifest)
    pending = ACTIVE.with_suffix('.'+output.name+'.tmp')
    write_json(pending,manifest)
    os.replace(pending,ACTIVE)
    print(ACTIVE)


if __name__=='__main__':
    main()
