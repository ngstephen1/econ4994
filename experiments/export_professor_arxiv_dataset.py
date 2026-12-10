"""Materialize the public data release from a verified local run (no upload)."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from run_professor_arxiv_43 import DEFAULT_OUTPUT, CONFIG, ROOT, revised_membership, io, study
from verify_professor_arxiv_43 import audit

PUBLIC = ROOT/'data/processed/professor_model/arxiv_43_huggingface'
CARD = ROOT/'reports/professor_model/arxiv_20261128/dataset_card.md'

def export(out):
    audit(DEFAULT_OUTPUT)
    out.mkdir(parents=True,exist_ok=False)
    src = ROOT/io.BASE
    source = {k:pd.read_parquet(src/(name+'.parquet')) for k,name in {
        'bank':'applicants_bank_view','private':'applicants_simulator_private','targets':'training_signals',
        'eta':'risk_measurement_noise_private','truth':'simulation_truth'}.items()}
    source['bank'] = revised_membership(source['bank'],yaml.safe_load(CONFIG.read_text()))
    splits = pd.read_csv(src/'applicant_splits.csv')
    inner = study.make_inner_splits(splits)
    assert len(splits)==100000 and inner.inner_split.value_counts().to_dict()=={'fit':64000,'validation':16000}
    contracts = pd.read_parquet(ROOT/'data/processed/professor_model/loan_contracts.parquet')
    configs = []
    def save(config,split,frame):
        p = Path('data')/config/(split+'.parquet')
        (out/p).parent.mkdir(parents=True,exist_ok=True)
        frame.reset_index(drop=True).to_parquet(out/p,index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(out/p),frame.reset_index(drop=True),check_exact=True)
        if not configs or configs[-1]['config_name']!=config:
            configs.append(dict(config_name=config,data_files=[]))
        configs[-1]['data_files'].append(dict(split=split,path=p.as_posix()))
    for i,scenario in enumerate(study.SCENARIOS,1):
        world = study.construct_world(**source,scenario_id=scenario)
        folder = DEFAULT_OUTPUT/scenario
        bank = world['bank'].merge(world['targets'],validate='one_to_one').merge(splits,validate='one_to_one')
        train = bank[bank.split.eq('train')].drop(columns='split').merge(inner,validate='one_to_one')
        evaluation = bank[bank.split.eq('evaluation')].drop(columns='split')
        save(f'scenario_{i}_observed','train',train)
        save(f'scenario_{i}_observed','test',evaluation.assign(inner_split=pd.Series([None]*len(evaluation),index=evaluation.index,dtype='string')).astype({'inner_split':'string'}))
        hidden = world['private'].merge(world['truth'],validate='one_to_one').merge(source['eta'],validate='one_to_one').merge(splits,validate='one_to_one')
        for split,name in [('train','train'),('evaluation','test')]:
            save(f'scenario_{i}_simulator',name,hidden[hidden.split.eq(split)].drop(columns='split'))
        evaluator = pd.read_parquet(folder/'true_profit.parquet')
        save(f'scenario_{i}_valuation','test',evaluator)
        policies = []
        for method in study.METHODS:
            pre = folder/method
            keys = ['scenario_id','method_id','applicant_id','bounded_PD']
            result = pd.read_parquet(pre/'predictions.parquet').merge(pd.read_parquet(pre/'decisions.parquet'),on=keys,validate='one_to_one').merge(pd.read_parquet(pre/'assessments.parquet'),on=keys,validate='one_to_one')
            policies.append(result)
        save(f'scenario_{i}_policies','test',pd.concat(policies,ignore_index=True))
    save('contracts','test',contracts)
    info = {'pretty_name':'Synthetic Lending under Imperfect Information','language':['en'],'license':'cc-by-4.0',
            'tags':['synthetic','tabular','economics','finance'],'configs':configs}
    configs[0]['default']=True
    (out/'README.md').write_text('---\n'+yaml.safe_dump(info,sort_keys=False)+'---\n\n'+CARD.read_text())
    summ = out/'summary'
    summ.mkdir()
    for name in ['groups.csv','portfolio.csv','calibration.csv','population.csv','ml_grid.csv','risk_diagnostics.csv','penalty_comparisons.csv']:
        shutil.copy2(DEFAULT_OUTPUT/name,summ/name)
    shutil.copy2(CONFIG,summ/'design.yaml')
    shutil.copy2(DEFAULT_OUTPUT/'models.json',summ/'models.json')
    shutil.copy2(ROOT/'reports/professor_model/arxiv_20261128/reproduce_tables.py',out/'reproduce_tables.py')
    hashes = {str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file()}
    (out/'sha256.json').write_text(json.dumps(hashes,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    export(PUBLIC)
