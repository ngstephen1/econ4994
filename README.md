# Who Gets a Loan When Default Risk Is Uncertain?

**Direct Discrimination, Risk Prediction, and Bank Profit**

Nguyen Phan Nguyen · Virginia Tech · December 2026

[Read the preprint (PDF)](reports/professor_model/arxiv_20261128/lending_preprint.pdf) · [Download the publication release](https://github.com/ngstephen1/econ4994/releases/tag/preprint-v1) · [Explore the synthetic dataset](https://huggingface.co/datasets/stephenmusaic/synthetic-lending-under-imperfect-information) 250 downloads Dec 24nd 2026

---

How does an explicit penalty on minority applicants affect lending and bank profit? Can gradient boosting improve on a simple linear lender? This paper compares ordinary least squares (OLS), the same OLS score with a group penalty, and gradient boosting. All three lenders face the same 20,000 loan requests and capital budget in each of two simulated risk environments.

| Outcome | Equal risk distributions | Systemic risk difference |
|---|---:|---:|
| Minority approval under OLS | 18.83% | 15.24% |
| Minority approval under OLS with the penalty | 6.01% | 4.75% |
| Expected profit change from adding the penalty | −0.14% | −0.19% |
| Expected profit change from using boosting instead of OLS | −28.12% | −8.88% |

The penalty was calibrated to approximately 6% minority approval in the first scenario and carried into the second. Boosting funded more borrowers in both scenarios and narrowed the approval gap only in the second. These results describe one matched synthetic population.

## Reproduce the results

The [replication guide](reports/professor_model/arxiv_20261128/README.md) explains how to reproduce the tables from the released loan records and build the eight-page PDF from LaTeX. The [result tables](reports/professor_model/arxiv_20261128/tables) contain the group outcomes, portfolio totals, and calibration and prediction diagnostics.

## Project history and licenses

The [research timeline](docs/CURRENT_RESEARCH.md) and [historical workflow guide](RESEARCH_GUIDE.md) document earlier experiments and presentations. The paper and dataset are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository code uses the [MIT license](LICENSE).
