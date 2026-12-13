"""Measure source-test eligibility under the fixed dashboard quality policy."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from data.manifests import load_data,write_json,digest
from preprocessing.preprocess import decode,validate_image,VERSION

result={}
for task in ['pneumonia','skin','brain']:
    data=load_data(task); rejected=[]
    for path in data['test']['images']:
        try: validate_image(decode(path),task,quality=True)
        except ValueError as error: rejected.append({'image':str(Path(path).relative_to(ROOT)),'reason':str(error)})
    result[task]={'test_images':len(data['test']['images']),'eligible':len(data['test']['images'])-len(rejected),
                  'rejected':rejected,'manifest_sha256':data['manifest_sha256'],'contract_version':VERSION,
                  'policy_source_sha256':digest(ROOT/'src/preprocessing/preprocess.py'),
                  'interpretation':'Model metrics use the full manifest test population; this separately measures application eligibility. No rules were tuned using test outcomes.'}
    print(task,result[task]['eligible'],'/',result[task]['test_images'],'eligible',flush=True)
write_json(ROOT/'outputs/repair-v3-verification/input_coverage.json',result)
