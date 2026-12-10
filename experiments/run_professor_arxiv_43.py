"""Revised two-scenario preprint study. Run with PYTHONPATH=src."""
import argparse
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from fair_lending.professor_model import group_blind, nov2_followup as study
from fair_lending.professor_model import nov2_followup_io as io
from fair_lending.professor_model.config import PROJECT_ROOT as ROOT
from fair_lending.professor_model.profit import assess_true_profit
from fair_lending.professor_model.small_penalty import adjust_penalty, group_criterion

CONFIG = ROOT / 'configs/professor_model/arxiv_43.yaml'
DEFAULT_OUTPUT = ROOT / 'results/metrics/professor_model/arxiv_43'

def revised_membership(bank, spec):
    """Condition on the requested count, independent of attributes, outcomes and split."""
    assert len(bank) == spec['population_rows'] and bank.applicant_id.is_monotonic_increasing
    rng = np.random.default_rng(np.random.SeedSequence(4994, spawn_key=(2,)))
    u = rng.random(len(bank))
    np.testing.assert_array_equal(u > .85, bank.B)
    order = np.argsort(u, kind='stable')
    b = np.zeros(len(bank), dtype=np.int8)
    b[order[-spec['minority_rows']:]] = 1
    return bank.assign(B=b)

def calibrate(control, audit, contracts, spec):
    records = {}
    def evaluate(tick):
        if tick in records:
            return
        delta = tick / spec['tick_denominator']
        adjusted = adjust_penalty(control, audit, delta)
        policy = study.optimize_policy(contracts, adjusted, study.EXACT_BUDGET)
        io.validate_policy_checks(policy['selection'], policy['checks'], study.EXACT_BUDGET)
        counts = group_criterion(policy['decisions'], audit)
        s = policy['selection']
        records[tick] = dict(tick=tick, delta=delta, minority_approved=counts['approved_B'],
            minority_eligible=counts['n_B'], majority_approved=counts['approved_A'],
            majority_eligible=counts['n_A'], cutoff=s['optimal_tau'], funded=s['total_funded_principal'])
    def rank(tick):
        row = records[tick]
        return (abs(100 * row['minority_approved'] - spec['target_percent_scenario_1'] * row['minority_eligible']), tick)
    for tick in spec['coarse_ticks']:
        evaluate(tick)
    center = min(records, key=rank)
    radius = spec['fine_radius_ticks']
    for tick in range(max(1, center - radius), center + radius + 1):
        evaluate(tick)
    best = min(records, key=rank)
    return records[best]['delta'], pd.DataFrame(records.values()).assign(selected=lambda t: t.tick == best)

def run(out):
    spec = yaml.safe_load(CONFIG.read_text())
    inputs = io._registered_inputs(ROOT)
    source = {k: pd.read_parquet(ROOT / io.BASE / (name + '.parquet')) for k, name in {
        'bank':'applicants_bank_view','private':'applicants_simulator_private','eta':'risk_measurement_noise_private',
        'truth':'simulation_truth','targets':'training_signals'}.items()}
    source['bank'] = revised_membership(source['bank'], spec)
    splits = pd.read_csv(ROOT / io.BASE / 'applicant_splits.csv')
    inner = study.make_inner_splits(splits)
    contracts = pd.read_parquet(ROOT / 'data/processed/professor_model/loan_contracts.parquet').sort_values('applicant_id').reset_index(drop=True)
    ids = contracts.applicant_id
    assert splits.split.value_counts().to_dict() == {'train':80000, 'evaluation':20000}
    np.testing.assert_array_equal(ids, sorted(splits.loc[splits.split.eq('evaluation'), 'applicant_id']))
    bank = source['bank']
    audit = bank.loc[bank.applicant_id.isin(ids), ['applicant_id','B']].reset_index(drop=True)
    np.testing.assert_array_equal(audit.applicant_id, ids)
    np.testing.assert_array_equal(contracts.Y, bank.loc[bank.applicant_id.isin(ids), 'Y'])
    audit.to_parquet(out / 'prediction_groups.parquet', index=False)
    bank[['applicant_id','B']].merge(splits, validate='one_to_one').groupby(['split','B']).size().rename('count').to_csv(out / 'population.csv')
    policies, grids, metadata = {}, [], {}
    delta = None
    for scenario in study.SCENARIOS:
        world = study.construct_world(**source, scenario_id=scenario)
        folder = out / scenario
        folder.mkdir()
        for name in ('truth','targets'):
            world[name].loc[world[name].applicant_id.isin(ids)].to_parquet(folder / (name + '.parquet'),index=False)
        options = {}
        if scenario == study.SCENARIOS[0]:
            observed = world['bank'].merge(world['targets'],validate='one_to_one').merge(splits,validate='one_to_one')
            refit = group_blind.fit_group_blind(observed.loc[:,group_blind.FIT_COLUMNS])
            options = dict(frozen_blind_model=refit, frozen_blind_predictions=group_blind.risk_estimates(observed, refit))
        fitted = study.fit_scenario_models(world['bank'],world['targets'],splits,inner,scenario,**options)
        metadata[scenario] = fitted['model_metadata']
        metadata[scenario]['scenario_1_ols_source'] = 'fresh refit with same training inputs' if options else None
        joblib.dump(fitted['ml_model'], folder / 'boosting.joblib')
        grids.append(fitted['validation_grid'])
        predictions = fitted['predictions']
        control = predictions.loc[predictions.method_id.eq('ols_control')].reset_index(drop=True)
        if delta is None:
            delta, attempts = calibrate(control, audit, contracts, spec)
            attempts.to_csv(out / 'calibration.csv',index=False)
        policies[scenario] = {}
        for method in study.METHODS:
            pred = adjust_penalty(control, audit, delta) if method == 'ols_penalty' else predictions.loc[predictions.method_id.eq(method)]
            bundle = study.optimize_policy(contracts, pred, study.EXACT_BUDGET)
            io.validate_policy_checks(bundle['selection'],bundle['checks'],study.EXACT_BUDGET)
            prefix = folder / method
            prefix.mkdir()
            for name in ('predictions','decisions','assessments','candidates'):
                bundle[name].to_parquet(prefix / (name+'.parquet'),index=False)
            io.write_json(prefix / 'selection.json',{k:bundle[k] for k in ('selection','checks')})
            policies[scenario][method] = prefix
        print('Frozen', scenario, flush=True)
    io.write_json(out / 'models.json',metadata)
    pd.concat(grids).to_csv(out/'ml_grid.csv',index=False)
    def hashes():
        return {str(p.relative_to(out)):io.file_hash(p) for p in sorted(out.rglob('*')) if p.is_file()}
    frozen = hashes()
    io.write_json(out/'freeze.json',dict(delta=delta,sha256=frozen))
    tables = {}
    for scenario, prefixes in policies.items():
        restored = {}
        for method, prefix in prefixes.items():
            restored[method] = json.loads((prefix / 'selection.json').read_text())
            for name in ('predictions','decisions','assessments'):
                restored[method][name] = pd.read_parquet(prefix / (name+'.parquet'))
        folder = out/scenario
        truth = pd.read_parquet(folder/'truth.parquet')[['applicant_id','true_PD']]
        profits = assess_true_profit(contracts,truth)
        profits.to_parquet(folder/'true_profit.parquet',index=False)
        result = study.evaluate_policies(restored,contracts,audit,profits,pd.read_parquet(folder/'targets.parquet'))
        for name, frame in result.items():
            tables.setdefault(name,[]).append(frame)
    tables = {k:pd.concat(v,ignore_index=True) for k,v in tables.items()}
    io.validate_result_cells(tables['portfolio'],tables['groups'])
    for k,frame in tables.items():
        frame.to_csv(out/(k+'.csv'),index=False)
    for rel,digest in frozen.items():
        assert io.file_hash(out/rel) == digest
    io.verify_hashes(inputs,ROOT)
    io.write_json(out/'manifest.json',dict(input_hashes=inputs,configuration=spec,delta=delta,
        sources={str(p.relative_to(ROOT)):io.file_hash(p) for p in [CONFIG,Path(__file__).resolve(), *sorted((ROOT/'src/fair_lending/professor_model').glob('*.py'))]},
        dependencies=io._dependencies(),outputs=hashes()))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    dest = ap.parse_args().output.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp)/'run'
        staging.mkdir()
        run(staging)
        staging.rename(dest)
