"""Prepare paper tables/plots from hash-verified frozen results. No fitting or lending.

Uses the Python standard library only. The paper source and native PGFPlots charts
are editable; this script changes reporting assets in this new report folder only.
"""
import csv
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SNAPSHOT = ROOT / "reports/professor_model/five_percent_penalty/evidence"
SCENARIOS = ("scenario_1_no_systemic", "scenario_2_systemic")
METHODS = ("ols_control", "ols_penalty", "ml_histgb")
LABELS = {"ols_control": r"Na\"ive OLS", "ols_penalty": "Discriminating OLS", "ml_histgb": "Gradient Boosting"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_table(name):
    with (SNAPSHOT / "tables" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, value):
    (HERE / name).write_text(value, encoding="utf-8")


def main():
    manifest_path = SNAPSHOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    bindings = {}
    for item in manifest["files"]:
        path = SNAPSHOT / item["copy"]
        if digest(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Frozen publication artifact does not match: {path}")
        bindings[str(path.relative_to(ROOT))] = item["sha256"]
    bindings[str(manifest_path.relative_to(ROOT))] = digest(manifest_path)
    provenance_path = HERE / "source_bindings.json"
    if provenance_path.exists():
        old = json.loads(provenance_path.read_text())
        if old["frozen_inputs"] != bindings:
            raise ValueError("Frozen source bindings changed; refuse report refresh")
    else:
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
        preservation = {name: digest(ROOT / name) for name in tracked if name and (ROOT / name).is_file()}
        provenance_path.write_text(json.dumps({
            "scope": "Reporting only; no new estimates, noise, populations, cutoff searches or experiments",
            "frozen_inputs": bindings,
            "git_head_at_start": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
            "tracked_file_preservation": preservation,
            "literature_sources": [
                "https://afajof.org/issue/volume-77-issue-1/",
                "https://faculty.haas.berkeley.edu/stanton/pdf/discrim.pdf",
                "https://doi.org/10.1016/j.jfineco.2021.05.047",
                "https://doi.org/10.1214/aos/1013203451",
            ],
            "literature_checked": "2026-11-12",
        }, indent=2) + "\n")

    groups = load_table("group_results.csv")
    policies = load_table("portfolio_results.csv")
    comparisons = load_table("method_comparisons.csv")
    assert len(groups) == 12 and len(policies) == 6
    by_group = {(r["scenario_id"], r["method_id"], int(r["B"])): r for r in groups}
    by_policy = {(r["scenario_id"], r["method_id"]): r for r in policies}
    by_compare = {(r["scenario_id"], r["method_id"]): r for r in comparisons}
    for scenario in SCENARIOS:
        for method in METHODS:
            p = by_policy[scenario, method]
            g = [by_group[scenario, method, b] for b in (0, 1)]
            assert [int(r["n_applicants"]) for r in g] == [16970, 3030]
            assert sum(int(r["number_approved"]) for r in g) == int(p["number_approved"])
            total_profit = sum(float(r["true_expected_portfolio_profit_USD"]) for r in g)
            assert abs(total_profit - float(p["true_expected_portfolio_profit_USD"])) < 1e-5

    rows = []
    for scenario in SCENARIOS:
        title = "1: No systemic differences" if scenario == SCENARIOS[0] else "2: Systemic differences"
        rows.append(r"\multicolumn{5}{l}{\textit{Scenario " + title + r"}} \\")
        for method in METHODS:
            a, b = (by_group[scenario, method, k] for k in (0, 1))
            gap = float(by_compare[scenario, method]["approval_gap_pp"])
            rows.append(f"{LABELS[method]} & {int(a['number_approved']):,} ({100*float(a['approval_rate']):.2f}\\%) & "
                        f"{int(b['number_approved']):,} ({100*float(b['approval_rate']):.2f}\\%) & "
                        f"{int(by_policy[scenario, method]['number_approved']):,} & {gap:+.3f} \\\\")
        rows.append(r"\addlinespace[3pt]")
    write("approval_rows.tex", "\n".join(rows) + "\n")

    rows = []
    for scenario in SCENARIOS:
        title = "1: No systemic differences" if scenario == SCENARIOS[0] else "2: Systemic differences"
        rows.append(r"\multicolumn{5}{l}{\textit{Scenario " + title + r"}} \\")
        for method in METHODS:
            p, c = by_policy[scenario, method], by_compare[scenario, method]
            rows.append(f"{LABELS[method]} & {float(p['true_expected_portfolio_profit_USD'])/1e6:,.3f} & "
                        f"{float(c['true_profit_difference_vs_control_pct']):+.4f}\\% & "
                        f"{100*float(p['capital_utilization']):.2f}\\% & "
                        f"{float(c['unused_capital_USD'])/1e6:,.3f} \\\\")
        rows.append(r"\addlinespace[3pt]")
    write("economic_rows.tex", "\n".join(rows) + "\n")

    rows = []
    for scenario in SCENARIOS:
        for method in METHODS:
            a, b = (by_group[scenario, method, k] for k in (0, 1))
            rows.append(f"{1 if scenario == SCENARIOS[0] else 2} & {LABELS[method]} & "
                        f"{float(a['true_profit_per_eligible_applicant_USD'])/1000:.2f} & "
                        f"{float(b['true_profit_per_eligible_applicant_USD'])/1000:.2f} \\\\")
    write("normalized_rows.tex", "\n".join(rows) + "\n")

    for i, scenario in enumerate(SCENARIOS, 1):
        with (HERE / f"plot_scenario_{i}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["method", "majority_rate", "minority_rate", "majority_profit_m", "minority_profit_m"])
            for j, method in enumerate(METHODS):
                a, b = (by_group[scenario, method, k] for k in (0, 1))
                writer.writerow([j, 100*float(a["approval_rate"]), 100*float(b["approval_rate"]),
                                 float(a["true_expected_portfolio_profit_USD"])/1e6,
                                 float(b["true_expected_portfolio_profit_USD"])/1e6])
    audit = {"snapshot_files_verified": len(manifest["files"]), "policy_rows": len(policies),
             "group_rows": len(groups), "group_denominators_verified": True,
             "group_profit_sums_verified": True, "new_experiments": 0}
    write("report_data_validation.json", json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
