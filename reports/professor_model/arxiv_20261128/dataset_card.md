# Synthetic Lending under Imperfect Information

A matched simulation of 100,000 fictitious borrowers under two risk scenarios. Exactly 43,000 are assigned to the minority group. The same 80,000 training IDs and 20,000 prediction IDs appear in both scenarios. The six portfolios are alternative decisions for the same people. The dataset contains no customer records, individual identifiers from real institutions, or actual repayment outcomes.

## Reading the data

With the Hugging Face datasets library:

```python
from datasets import load_dataset
repo = "stephenmusaic/synthetic-lending-under-imperfect-information"
train = load_dataset(repo, "scenario_1_observed", split="train")
decisions = load_dataset(repo, "scenario_2_policies", split="test")
```

Download the complete repository and run `python reproduce_tables.py` to reproduce twelve group cells and six portfolio totals from the applicant-level files. Dependencies are pandas, NumPy and PyArrow. Dollar amounts are synthetic USD. When joining tables, match on applicant ID within a scenario. Policy rows additionally require method ID.

| Configuration | Rows | Contents |
|---|---|---|
| scenario_1_observed and scenario_2_observed | 80,000 train + 20,000 test each | Synthetic applicant ID, income Y, debt-to-income D, minority indicator B, credit proxy C and noisy risk target PN. Inner split identifies the 64,000 fitting and 16,000 validation observations within training. PN on test rows is released for diagnostics. |
| scenario_1_simulator and scenario_2_simulator | 80,000 train + 20,000 test each | Hidden log income, scenario-specific epsilon, credit noise omega, signal noise eta, logistic risk components P_income and P_other, and their product true_PD. These files are for simulation checks and evaluation only. |
| contracts | 20,000 test | Income Y, installment base ell_i, requested principal L_i, period count T, income fraction theta, per-period rate r and payment rule identifier. |
| scenario_1_policies and scenario_2_policies | 60,000 test each | Three methods per applicant. Raw and clipped scores, common cutoff, approvals, requested and funded amounts, status and lender-perceived expected receipts and profit. |
| scenario_1_valuation and scenario_2_valuation | 20,000 test each | Evaluator-only true risk and expected receipts/profit if the loan were made. Count profit only for approved loans when constructing portfolios. |

## Design and intended use

Scenario 1 draws risk determinants independently of the group assignment. Scenario 2 adds one standard deviation to the minority hidden factor and updates its credit proxy, true risk and noisy target using the same residuals. Both estimators use Y, D and C in Scenario 1 and add B in Scenario 2. The penalized rule adds 0.00109 times B to the raw OLS score before clipping. This common coefficient was chosen by matching Scenario 1 minority approval to approximately 6% using prediction-cohort counts. Profit and Scenario 2 outcomes played no part in calibration.

All three banks use indivisible score ties, whole loans and a common cutoff under the same capital limit. The test split is held out from model fitting but used to calibrate the illustrative penalty. Conditional per-period default probability and undiscounted profits follow a stylized contract. One population and one noise draw support teaching, replication and policy comparisons within this simulation. They do not support demographic inference or recommendations for real credit decisions.

## Attribution and license

Nguyen Phan Nguyen (2026), *Synthetic Lending under Imperfect Information*, Hugging Face dataset. Cite the repository revision used. The dataset is available under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Group labels are abstract binary categories. The 43% share is a study design choice.
