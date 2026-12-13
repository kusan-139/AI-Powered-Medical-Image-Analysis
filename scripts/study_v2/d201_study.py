"""Run or resume selected independent arms without overwriting previous evidence."""
import argparse
from pathlib import Path
import subprocess
import sys
from d201_data import TASKS, ENCODERS, OUT, ROOT, prepare, read, digest


def run(task,script,arguments,name):
    cmd=[sys.executable,'-u',str(Path(__file__).with_name(script)),*arguments]
    log=OUT/task/(name+'.log')
    with log.open('a',encoding='utf8') as handle:
        print(subprocess.list2cmdline(cmd),file=handle,flush=True)
        with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,errors='replace') as proc:
            for line in proc.stdout:
                print(line,end='',file=handle,flush=True)
                print(line,end='',flush=True)
            return proc.wait()==0


def complete(path):
    return path.is_file() and read(path)['status']=='validation early stopping'


def study(task,preparing):
    root=OUT/task
    if (root/'candidate.pt').exists() and not (root/'frozen.json').exists():
        raise ValueError('Protected inference checkpoint. Use a separate full study archive for training.')
    if (root/'test.json').exists():
        if digest(root/'frozen.json')!=read(root/'test.json')['frozen']:
            raise ValueError('Frozen report mismatch')
        print(task,'already evaluated',flush=True)
        return True
    encoders=ENCODERS if task=='brain' else ('densenet201',)
    needed=[enc for enc in encoders if not complete(root/'train'/(enc if task=='brain' else '')/'status.json')]
    if needed:
        if preparing:
            import time
            for _ in range(360):
                if (root/'val-boxes.json').exists():
                    break
                time.sleep(10)
            else:
                raise TimeoutError('Input preparation incomplete')
        else:
            prepare(task)
    ok=True
    for enc in needed:
        if task=='brain':
            ok=run(task,'d201_mri_train.py',[enc],enc) and ok
        else:
            ok=run(task,'d201_train.py',[task],'train')
    if not ok:
        return False
    if task=='brain':
        return run(task,'d201_mri_eval.py',[],'evaluate')
    return run(task,'d201_eval.py',[task],'evaluate')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=TASKS)
    parser.add_argument('--preparing',action='store_true',help='separate preparation process already started')
    args=parser.parse_args()
    failed=[]
    for task in args.tasks:
        try:
            if not study(task,args.preparing):
                failed.append(task)
        except Exception:
            import traceback
            traceback.print_exc()
            failed.append(task)
    if failed:
        raise SystemExit(f'Incomplete tasks {failed}')
