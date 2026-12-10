"""Read the saved study and independently reconstruct groups, risk, approvals and profits."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from fair_lending.professor_model import nov2_followup_io as io
from fair_lending.professor_model.config import PROJECT_ROOT as ROOT

def audit(out):
    manifest = json.loads((out/'manifest.json').read_text())
    for root, entries in ((ROOT,manifest['input_hashes']), (ROOT,manifest['sources']), (out,manifest['outputs'])):
        io.verify_hashes(entries,root)
    src = ROOT/io.BASE
    bank = pd.read_parquet(src/'applicants_bank_view.parquet').set_index('applicant_id').sort_index()
    private = pd.read_parquet(src/'applicants_simulator_private.parquet').set_index('applicant_id').loc[bank.index]
    eta = pd.read_parquet(src/'risk_measurement_noise_private.parquet').set_index('applicant_id').loc[bank.index,'eta']
    splits = pd.read_csv(src/'applicant_splits.csv').set_index('applicant_id').loc[bank.index,'split']
    take = splits.eq('evaluation')
    ids = bank.index[take]
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence(4994,spawn_key=(2,))))
    rank = pd.Series(generator.uniform(size=len(bank)),index=bank.index).rank(method='first')
    minority = rank.gt(57000)
    group = minority[take].to_numpy()
    assert minority.sum() == 43000 and len(ids) == 20000
    actual = pd.read_parquet(out/'prediction_groups.parquet').set_index('applicant_id')
    np.testing.assert_array_equal(actual.loc[ids,'B'],group)
    loans = pd.read_parquet(ROOT/'data/processed/professor_model/loan_contracts.parquet').set_index('applicant_id').loc[ids]
    np.testing.assert_array_equal(loans.Y,bank.loc[ids,'Y'])
    tables = pd.read_csv(out/'groups.csv',float_precision='round_trip').set_index(['scenario_id','method_id','B'])
    portfolios = pd.read_csv(out/'portfolio.csv',float_precision='round_trip').set_index(['scenario_id','method_id'])
    attempts = pd.read_csv(out/'calibration.csv',float_precision='round_trip')
    assert attempts.selected.sum() == 1
    coarse = manifest['configuration']['coarse_ticks']
    distance = lambda r:(abs(100*r.minority_approved-6*r.minority_eligible),r.tick)
    center = min(attempts[attempts.tick.isin(coarse)].itertuples(),key=distance).tick
    assert set(attempts.tick) == set(coarse) | set(range(max(1,center-9),center+10))
    winner = min(attempts.itertuples(),key=distance)
    assert winner.selected and winner.delta == manifest['delta']
    for idx, scenario in enumerate(io.SCENARIOS):
        p = expit(.52-.65*private.log_Y)*expit(4+.06*bank.D+private.epsilon+idx*minority)
        pn = .8*p + eta
        folder = out/scenario
        truth = pd.read_parquet(folder/'truth.parquet').set_index('applicant_id').loc[ids,'true_PD']
        np.testing.assert_allclose(truth,p[take],rtol=1e-14)
        target = pd.read_parquet(folder/'targets.parquet').set_index('applicant_id').loc[ids,'PN']
        np.testing.assert_allclose(target,pn[take],rtol=0,atol=1e-15)
        features = [np.ones(len(bank)),bank.Y,bank.D,.4*(private.epsilon+idx*minority)+private.omega]
        if idx:
            features.append(minority)
        x = np.column_stack(features)
        coefs = np.linalg.lstsq(x[~take],pn[~take],rcond=None)[0]
        ols = x[take] @ coefs
        # Equivalent geometric sum, separately evaluated from the payment/survival matrices.
        factor = 1.05*(1-p[take].to_numpy())
        profit = loans.ell_i.to_numpy()*sum(factor**t for t in range(1,31))-loans.L_i.to_numpy()
        np.testing.assert_allclose(profit,pd.read_parquet(folder/'true_profit.parquet').set_index('applicant_id').loc[ids,'expected_profit_true'],rtol=1e-13)
        for method in io.METHODS:
            path = folder/method
            pred = pd.read_parquet(path/'predictions.parquet').set_index('applicant_id').loc[ids]
            if method != 'ml_histgb':
                np.testing.assert_allclose(pred.raw_PD,ols+(manifest['delta']*group if method=='ols_penalty' else 0),atol=1e-14,rtol=0)
            s = json.loads((path/'selection.json').read_text())
            tau = s['selection']['optimal_tau']
            mask = pred.bounded_PD.le(tau).to_numpy() if tau is not None else np.zeros(len(ids),bool)
            np.testing.assert_array_equal(mask,pd.read_parquet(path/'decisions.parquet').set_index('applicant_id').loc[ids,'approved'])
            assert s['checks']['independent_exact_enumeration_passed']
            assert sum(map(Fraction,loans.L_i.to_numpy()[mask])) <= Fraction(s['selection']['available_bank_capital'])
            if idx==0 and method=='ols_penalty':
                assert (mask & group).sum() == winner.minority_approved
            for b in (0,1):
                row = tables.loc[(scenario,method,b)]
                approved = mask & (group==b)
                assert (row.number_approved,row.n_applicants)==(approved.sum(),(group==b).sum())
                assert math.isclose(row.true_expected_portfolio_profit_USD,math.fsum(profit[approved]),rel_tol=1e-13)
            row = portfolios.loc[(scenario,method)]
            assert row.number_approved == mask.sum()
            assert math.isclose(row.true_expected_portfolio_profit_USD,math.fsum(profit[mask]),rel_tol=1e-13)
    print('Verified 43,000 minority identities, both risk equations, training-only OLS replay, grid selection, six portfolios and twelve group cells.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/metrics/professor_model/arxiv_43')
    audit(parser.parse_args().output)
