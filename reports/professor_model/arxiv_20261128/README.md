# November 28 lending preprint

[Read the eight-page paper](lending_preprint.pdf) or [download the arXiv TeX source archive](arxiv_source.zip). The source archive compiled in a clean directory and all eight pages matched the delivered PDF pixel for pixel. The literature review cites eight works. Pages 4–5 present the group approval and profit figures and portfolio results. Appendix A plots the penalty calibration and compares borrower counts with capital use. Appendix B gives exact group counts, prediction errors, unused capital and replication details. The paper and the [group outcomes](tables/groups.csv), [portfolios](tables/portfolio.csv), [penalty search](tables/calibration.csv) and [allocation changes](tables/penalty_comparisons.csv) report one matched synthetic realization. See also the [approval figure](approvals.pdf) and [group profit figure](profit.pdf).

Exactly 43,000 of 100,000 simulated applicants are assigned to the minority group. The 80,000 training and 20,000 prediction IDs are shared across scenarios. A common penalty of 0.00109 gives 518/8,618 minority approvals in Scenario 1 (6.01%) and 409/8,618 in Scenario 2 (4.75%). Relative to OLS, it lowers true expected bank profit by $3.42 million and $4.58 million. Boosting earns 28.12% and 8.88% less than OLS. OLS produces the smaller absolute approval gap in Scenario 1 and boosting produces the smaller gap in Scenario 2.

## Reproduction

The [versioned Hugging Face dataset](https://huggingface.co/datasets/stephenmusaic/synthetic-lending-under-imperfect-information/tree/8a352e156a8c9dc39f09e0585aec721a0b3e3cb2) includes individual loan requests, decisions, evaluator outcomes, group and portfolio summaries, and the table-reproduction script. From a fresh Python environment:

```sh
python -m pip install huggingface_hub pandas numpy pyarrow
hf download stephenmusaic/synthetic-lending-under-imperfect-information --repo-type dataset --revision 8a352e156a8c9dc39f09e0585aec721a0b3e3cb2 --local-dir lending-data
python lending-data/reproduce_tables.py
```

The script recomputes approvals and expected profits from individual requests and checks all six portfolios and twelve group rows. To rebuild the paper, extract [the source archive](arxiv_source.zip) into an empty directory and run `latexmk -pdf main.tex` there. The archive includes the four final figures, table fragments and bibliography.

## Study implementation

The [configuration](../../../configs/professor_model/arxiv_43.yaml), [study runner](../../../experiments/run_professor_arxiv_43.py) and [independent audit](../../../experiments/verify_professor_arxiv_43.py) document the simulation. The full runner requires frozen intermediate inputs from the historical experiments. The public dataset supports the table checks above directly. The [verification record](verification.json) contains checksums for the final exhibits, source archive and PDF.
