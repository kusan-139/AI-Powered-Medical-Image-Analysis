"""Validate report links, freeze receipts and test evidence for the four independent decisions."""
from importlib import metadata
import re
import shutil
from common import *
from confirm import verify


def main():
    before=read(STUDY/'protected-before.json')
    assert read(STUDY/'protected-after.json')==dict(changes=[],files=len(before))
    for name in ('suite-before','suite-final','dashboard-js'):
        assert (STUDY/(name+'.exit')).read_text().strip()=='0'
    reference={}
    for line in (ROOT/'requirements-repair.lock.txt').read_text().splitlines():
        if '==' in line and not line.startswith('#'):
            name,version=line.split('==')
            try:
                actual=metadata.version(name)
            except metadata.PackageNotFoundError:
                actual=None
            reference[name]=dict(locked=version,installed=actual,match=version==actual)
    write_json(STUDY/'dependency-comparison.json',reference)
    commands={
        'pneumonia':['features.py pneumonia val','features.py pneumonia train calibration','features.py pneumonia test',
                     'classification.py pneumonia','heads.py pneumonia'],
        'skin':['features.py skin val','features.py skin calibration','features.py skin test','classification.py skin','classification.py latency'],
        'brain':['mri.py audit','mri.py fit','mri.py historical'],
        'oct':['features.py oct val','classification.py oct-dev','features.py oct train calibration','features.py oct test','classification.py oct','heads.py oct']}
    for task in TASKS:
        out=run(task)
        assert (out/'RUN.md').is_file() and read(out/'source-integrity.json')['discrepancies']==[]
        h=digest(out/'frozen.json')
        spec=verify(out/'frozen.json',h)
        receipt=read(out/'rehearsal/result.json')
        assert receipt['bundle_sha256']==h and receipt['loaded_source_sha256']==spec['sha256'][spec['source']]
        if task=='oct':
            assert read(out/'external-fixture.json')['rejected_wrong_digest']
            assert read(out/'historical-candidate/result.json')['bundle_sha256']==h
        for name in ('suite-before.log','suite-final.log','suite-before.exit','suite-final.exit'):
            shutil.copyfile(STUDY/name,out/name)
        dest=out.relative_to(ROOT).as_posix()
        invocation=f'python -u scripts/study_v2/confirm.py {task} --sha256 {h}'
        code='\n'.join('python -u scripts/study_v2/'+c for c in commands[task])
        lines=['# Run commands','',
               'Run from the project root. Shared inventory, linkage, application checks and final verification are in [the reproduction record](../../REPRODUCTION.md). The before and final test logs and exits are attached in this run directory.','',
               '```powershell',code,'```','','The frozen bundle and actual loaded-head receipts are in frozen.json and rehearsal/result.json.',
               'Use a new output directory for each scoring invocation. The engineering rehearsal uses development cases.','',
               '```powershell',invocation+f' --rehearse --out {dest}/repeat-rehearsal','```','']
        if task=='skin':
            lines.append('After independent curator adjudication, score the pseudonymized consecutive clinic cohort with this exact frozen rule.')
        elif task=='oct':
            lines.append('The candidate-specific external path was exercised with an engineering-only four-class manifest. This version failed the historical gates. The invocation below identifies the frozen scorer for reproducibility; no independent run or publication is recommended for this candidate.')
        else:
            lines.append('This candidate failed development. The scorer rejects independent confirmation for this version. The intake invocation below identifies the version and its closed gate.')
        lines+=['','```powershell',invocation+f' --manifest cohort/{task}.jsonl --out {dest}/independent-01','```','',
                'Cohort eligibility, reference standards, linkage and sample-size rationale are in [the intake record](../../COHORT_INTAKE.md).']
        (out/'COMMANDS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
        fp={p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifacts.json'}
        write_json(out/'artifacts.json',fp)
    for p in [STUDY/'DECISIONS.md',STUDY/'REPRODUCTION.md',*STUDY.glob('*/20261123-01/COMMANDS.md')]:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            assert (p.parent/link).is_file(),(p,link)
    print('Verified 4 run receipts and linked deliverables;',len(before),'protected files;',sum(not v['match'] for v in reference.values()),'dependency lock differences.')

if __name__=='__main__':
    main()
