"""Run in a downloaded dataset checkout: python reproduce_tables.py (pandas, pyarrow, numpy)."""
from pathlib import Path
import math
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
groups = pd.read_csv(root/'summary/groups.csv').set_index(['scenario_id','method_id','B'])
portfolios = pd.read_csv(root/'summary/portfolio.csv').set_index(['scenario_id','method_id'])
contracts = pd.read_parquet(root/'data/contracts/test.parquet')
for i in (1,2):
    prefix = root/'data'
    observed = pd.read_parquet(prefix/f'scenario_{i}_observed/test.parquet')
    private = pd.read_parquet(prefix/f'scenario_{i}_simulator/test.parquet')
    policies = pd.read_parquet(prefix/f'scenario_{i}_policies/test.parquet')
    rows = observed[['applicant_id','B']].merge(contracts,validate='one_to_one').merge(private[['applicant_id','true_PD']],validate='one_to_one')
    q = (1+rows.r)*(1-rows.true_PD)
    rows['loan_profit'] = rows.ell_i*sum(q**t for t in range(1,31))-rows.L_i
    funded = policies.merge(rows,on='applicant_id',validate='many_to_one')
    for (s,m),cell in funded.groupby(['scenario_id','method_id']):
        assert len(cell)==20000 and cell.applicant_id.is_unique
        mask = cell.approved
        np.testing.assert_array_equal(mask,cell.bounded_PD.le(cell.optimal_tau))
        assert math.isclose(math.fsum(cell.loc[mask,'loan_profit']),portfolios.loc[(s,m),'true_expected_portfolio_profit_USD'],abs_tol=1e-5,rel_tol=0)
        for b,g in cell.groupby('B'):
            row = groups.loc[(s,m,b)]
            assert (len(g),g.approved.sum())==(row.n_applicants,row.number_approved)
            assert math.isclose(g.approved.mean(),row.approval_rate,abs_tol=1e-15)
            assert math.isclose(math.fsum(g.loc[g.approved,'loan_profit']),row.true_expected_portfolio_profit_USD,abs_tol=1e-5,rel_tol=0)
        print(s,m,int(mask.sum()),round(math.fsum(cell.loc[mask,'loan_profit']),2))
