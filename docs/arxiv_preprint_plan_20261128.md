# Lending paper for arXiv

Prepare a polished research preprint for an economics audience. Target Sunday, November 29, 2026 for submission. Public announcement depends on arXiv processing.

## Agreed scope
- Keep the central question about how a bank’s risk score changes minority credit access and expected profit. Compare OLS, penalized OLS and gradient boosting under two risk scenarios.
- Use Sergio’s question, method, finding structure. The [existing manuscript](../reports/professor_model/paper_four_pages_20261118/main.tex) provides the short version and the [longer draft](../reports/professor_model/final_paper_20261112/lending_under_imperfect_information.tex) gives the detailed methods.
- The November 19 draft already opens with a research question and describes its method and findings. Keep that structure. The meeting decision was to replace the primary tables with results from the revised design and keep the two scenarios. Write the final answers from the rerun, including any changes in the profit ranking or approval gaps.
- In that draft, 3,030 of 20,000 prediction applicants are minority borrowers (15.15%). Penalized OLS approves 383 of them in Scenario 1 (12.64%) and 154 in Scenario 2 (5.08%). Sergio’s suggested 6% target halves the previous penalized approval rate in Scenario 1. The proposed 43% minority share changes the population in both scenarios.

## Proposed sequence
1. Document the revised minority share, the Scenario 1 approval target, and the common penalty selection rule before evaluating profit. Apply the same selected penalty in Scenario 2 and report its observed approval rate. Disclose calibration on the prediction cohort. Refit on training data and verify all six policy portfolios from prediction IDs alone. Update every numerical claim from those results.
2. Build the full manuscript around one set of primary results. Explain the observed and hidden variables, noisy target, group shift, information change, lending contracts, cutoff and tie rule. Show group approvals, signed profit changes and capital use. Distinguish a single synthetic realization from evidence about actual lenders. Place calibration and reproduction details in an appendix. Defer the optional decile comparison.
3. Sunday: reconcile tables, figures and abstract. Verify primary literature and author attribution. Compile a minimal TeX archive from a clean directory, include the compiled bibliography and figure inputs, and inspect the rendered pages. Prepare title, abstract, authors, category and license for author review.
4. Check account and endorsement eligibility early. Inspect the arXiv-generated preview before the author confirms submission. Record the actual submission status. See [submission guidance](https://info.arxiv.org/help/submit/index.html) and [endorsement](https://info.arxiv.org/help/endorsement.html).

## Open questions
- Sunday is the submission target. If the new results still need verification, the proposed fallback is to send Sergio a progress update and move the public submission date. The author confirmed that verification takes priority over Sunday.
- Confirm author list and preferred publication name, Sergio’s contribution credit, category eligibility and license before public submission.

## Implementation update

The author selected the revised design. The [paper and replication package](../reports/professor_model/arxiv_20261128/README.md) report the verified results. The author also approved public dataset publication under CC BY 4.0 as stephenmusaic/synthetic-lending-under-imperfect-information. The [public dataset](https://huggingface.co/datasets/stephenmusaic/synthetic-lending-under-imperfect-information/tree/8a352e156a8c9dc39f09e0585aec721a0b3e3cb2) is published and its release files were independently downloaded without credentials and verified.
