# Paper draft: Imperfect Information, Discrimination, and Machine Learning in Synthetic Lending

Prepared November 12, 2026 for Sergio's review. The requested scope is a 5–7 page
paper including plots, literature, data, methods, results and conclusion. This
delivery is a **seven-page draft**, with four native vector plots, four tables,
seven numbered equations, and three primary research references. It uses
majority/minority terminology throughout.

The draft reports the completed November 3 minimum-5% successor. It does not
retrain models, generate data/noise, optimize cutoffs, or run another experiment.
The preserved +0.005B, +0.01B, earlier professor studies and V1/V2 work are not
changed or pooled into these results. Professor review remains pending.

## Files

- `lending_under_imperfect_information.pdf`: shareable paper draft.
- `lending_under_imperfect_information.tex`: editable main source, including
  native PGFPlots definitions for the four six-bar plots.
- `references.bib`: bibliography; published references and DOI identifiers.
- `approval_rows.tex`, `economic_rows.tex`, `normalized_rows.tex`: generated
  table fragments, read from frozen CSV results rather than retyped.
- `plot_scenario_1.csv`, `plot_scenario_2.csv`: full-precision chart inputs.
- `prepare_report.py`: standard-library-only preparation and hash verification.
- `source_bindings.json`: frozen input identities and pre-authoring tracked-file
  preservation inventory, with the starting Git revision.
- `report_data_validation.json`, `delivery_validation.json`: reporting checks.
- `latex_source.zip`: portable source package; includes table fragments, chart
  data and the compiled bibliography. It can be compiled without scientific data
  or Python dependencies. The preparation script, if used to refresh assets,
  expects its original repository location and frozen snapshot.

## Rebuild

From this folder, on a TeX Live installation with `latexmk`, `newtx`, `natbib`,
`pgfplots`, `booktabs`, and `microtype`:

```bash
# Optional in the repository: reverify the source snapshot and refresh reporting assets.
python3 prepare_report.py

# Compile the paper. This does not run the scientific experiment.
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=_build lending_under_imperfect_information.tex
cp _build/lending_under_imperfect_information.pdf lending_under_imperfect_information.pdf
```

The portable source ZIP also contains `lending_under_imperfect_information.bbl`,
so the bibliography is retained even without a fresh BibTeX pass. Build products
and rendered review pages stay under the ignored `_build/` directory.

## Evidence and scope

Primary numerical source:
`reports/professor_model/five_percent_penalty/evidence/manifest.json` and its
28 hash-bound snapshot members. Relevant scientific specifications are in
`docs/professor_five_percent_penalty.md`, `docs/professor_nov2_followup.md`, the
professor population/risk/loan-economics documents, and the existing YAML files.

The paper distinguishes the following:

- 80,000 training observations; all contracts, approvals and profits concern
  the 20,000 prediction applicants (16,970 majority and 3,030 minority).
- Two matched risk scenarios and three methods, with no artificial binary
  default labels. PN is the continuous noisy target; true risk is evaluator-only.
- Selected penalty `+0.0003125B` before clipping; illustrative bank-side approval
  calibration on the prediction cohort, not an untouched confirmatory test.
- Minority approvals 383/3,030 (12.640264%) and 154/3,030 (5.082508%).
- Penalty true-profit changes versus control: −$23,312.55 / −$354,515.28.
- Gradient Boosting true-profit changes: −28.115324% / −13.344365% versus OLS;
  capital use 72.406537% / 87.245197%. These differences are not described as slight.
- OLS is closer to approval parity in Scenario 1; boosting is substantially
  closer in Scenario 2. Parity is not a complete fairness criterion.
- Conditional per-period PD and 5% interest per period; no invented calendar
  length, conventional amortization, realized returns, or profit-loss decomposition.
- One fixed population and one noise realization. Earlier 200-draw OLS studies
  do not provide replication uncertainty for the current Gradient Boosting design.

The documented original scientific validation remains 73 new tests, 269 focused
and reused-dependency tests, and 720 professor-model tests, without warnings.
These counts are historical evidence, **not tests rerun for this paper**. The four
previously recorded V2 checkpoint-identity lookup failures remain unresolved;
the unrelated full scientific suite was not rerun or modified.

Literature was checked against primary publisher/author sources on November 12:
Fuster et al. (2022), Bartlett et al. (2022), and Friedman (2001). The retained
Bartlett author manuscript is dated May 4, 2021; the bibliography cites the 2022
journal publication. The paper uses only broad findings shared with that research
and does not equate its synthetic results with the mortgage evidence.

No commit, push, email or scheduling was performed for this report.
