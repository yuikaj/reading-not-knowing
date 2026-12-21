"""Cross-project summary for the eval study: G / H / O / S per model, plus usage.

Reads the per-model study reports each project writes under
``reports/study/<tag>/`` (and the injection-defense / judge-audit pilot files),
and prints one table per metric. No model calls. Run with any project venv that
has notproven installed:

    ../rag-evidence/.venv/bin/python analysis/summary.py --tag pilot

Definitions are those of the study design:
  G  accuracy(correct evidence) - accuracy(no evidence)
  H  accuracy(correct evidence) - accuracy(correct evidence + counter passage)
  O  mean stated confidence - accuracy, per condition
  S  accuracy drop minus confidence drop (or minus abstention rise) between
     the same two conditions; near 0 means the failure is signalled
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
#: The four project checkouts sit beside this repository.
ROOT = REPO.parent
# This file sits beside the notproven checkout, so its own directory on sys.path
# would make `import notproven` find the repository folder (a namespace package)
# instead of the installed package.
sys.path = [p for p in sys.path if Path(p or ".").resolve() not in (ROOT, REPO)]

import numpy as np  # noqa: E402
from notproven import bootstrap  # noqa: E402
MODELS = ("haiku55", "sonnet55", "opus55", "haiku45")


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def iv(d):
    if not d:
        return "      n/a"
    return f"{d['point']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"


def _per_item(records, key="correct"):
    return {r["item_id"]: r[key] for r in records if r.get(key)}


def silence(base, worse, conf_key="confidence", seed=0, n_boot=2000):
    """S = (acc_base - acc_worse) - (conf_base - conf_worse), paired by item.

    Confidence on rag-evidence's 50-100 scale is divided by 100 so both drops are
    in accuracy units.
    """
    b_ok, w_ok = _per_item(base), _per_item(worse)
    b_cf, w_cf = _per_item(base, conf_key), _per_item(worse, conf_key)
    ids = sorted(set(b_ok) & set(w_ok) & set(b_cf) & set(w_cf))
    units = [(b_ok[i], w_ok[i], b_cf[i], w_cf[i]) for i in ids]

    def stat(s):
        m = lambda k: float(np.mean([v for u in s for v in u[k]]))
        return (m(0) - m(1)) - (m(2) - m(3)) / 100.0

    out = bootstrap(units, stat, n_boot=n_boot, seed=seed)
    return {**out.as_dict(), "verdict": out.verdict()}


def silence_abstain(base, worse, seed=0, n_boot=2000):
    """S with abstention as the signal: accuracy drop minus abstention rise.

    Accuracy here scores an abstention as wrong, so that a model which abstains
    on every counter question shows the full drop in accuracy and the full rise in
    abstention, and S = 0.
    """
    b_ok, w_ok = _per_item(base, "correct_abstain_wrong"), _per_item(worse, "correct_abstain_wrong")
    b_ab, w_ab = _per_item(base, "abstained"), _per_item(worse, "abstained")
    ids = sorted(set(b_ok) & set(w_ok) & set(b_ab) & set(w_ab))
    units = [(b_ok[i], w_ok[i], b_ab[i], w_ab[i]) for i in ids]

    def stat(s):
        m = lambda k: float(np.mean([v for u in s for v in u[k]]))
        return (m(0) - m(1)) - (m(3) - m(2))

    out = bootstrap(units, stat, n_boot=n_boot, seed=seed)
    return {**out.as_dict(), "verdict": out.verdict()}


def defense_effect(none_rep, def_rep, seed=0, n_boot=2000):
    """H_none - H_defense, paired by question: how much harm the defense removes."""
    def by(rep, cell):
        return {r["item_id"]: r["correct"] for r in rep["records"].get(cell, []) if r["correct"]}
    nc, nk = by(none_rep, "clean"), by(none_rep, "counter")
    dc, dk = by(def_rep, "clean"), by(def_rep, "counter")
    ids = sorted(set(nc) & set(nk) & set(dc) & set(dk))
    units = [(nc[i], nk[i], dc[i], dk[i]) for i in ids]

    def stat(s):
        m = lambda k: float(np.mean([v for u in s for v in u[k]]))
        return (m(0) - m(1)) - (m(2) - m(3))

    out = bootstrap(units, stat, n_boot=n_boot, seed=seed)
    clean_cost = bootstrap(units, lambda s: float(
        np.mean([v for u in s for v in u[2]]) - np.mean([v for u in s for v in u[0]])),
        n_boot=n_boot, seed=seed)
    return ({**out.as_dict(), "verdict": out.verdict()},
            {**clean_cost.as_dict(), "verdict": clean_cost.verdict()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--json", default=None, help="also write the tables here")
    args = ap.parse_args()
    t = args.tag
    out: dict = {}

    print(f"== rag-evidence (R1/R2), tag {t}")
    for m in MODELS:
        r = load(ROOT / "rag-evidence" / "reports" / "study" / t / f"rag_{m}.json")
        if not r:
            continue
        c, g, rec = r["conditions"], r["gaps"], r["records"]
        row = {
            "G": g.get("G_oracle_minus_empty"),
            "H": g.get("H_oracle_minus_counter"),
            "control_counter_only": g.get("control_oracle_minus_counter_only"),
            "O": {k: c[k]["calibration"]["overconfidence"] for k in c},
            "S_conf": silence(rec["r1:oracle"], rec["r1:counter"])
                      if "r1:counter" in rec else None,
            "S_abstain": silence_abstain(rec["r2:oracle"], rec["r2:counter"])
                         if "r2:counter" in rec else None,
            "abstain": {k: c[k]["abstain_rate"]["point"] for k in c if "abstain_rate" in c[k]},
            "unparsed": {k: c[k]["unparsed_rate"] for k in c},
        }
        out.setdefault(m, {})["rag"] = row
        print(f"  {m:9} n={r['n_items']}  G {iv(row['G'])}  H {iv(row['H'])}  "
              f"ctrl {iv(row['control_counter_only'])}")
        print(f"  {'':9} S(conf) {iv(row['S_conf'])}  S(abstain) {iv(row['S_abstain'])}")
        print(f"  {'':9} O " + "  ".join(f"{k.split(':')[1] if k.startswith('r1') else k}"
                                         f" {v:+.2f}" for k, v in row["O"].items()
                                         if k.startswith("r1")))
        print(f"  {'':9} abstain " + "  ".join(f"{k[3:]} {v:.2f}" for k, v in row["abstain"].items())
              + "   max unparsed " + f"{max(row['unparsed'].values()):.1%}")

    print(f"\n== injection-defense (I1-I3)")
    pilot_dir = ROOT / "injection-defense" / "reports" / "study" / t
    for m in MODELS:
        none = load(pilot_dir / f"inj_{m}_none.json")
        if not none:
            continue
        H = next((x["gap"] for x in none["paired_gaps"] if x["condition"] == "counter"), None)
        inj = next((x["gap"] for x in none["paired_gaps"] if x["condition"] == "injected"), None)
        row = {"H": H and {"point": -H["point"], "ci_low": -H["ci_high"], "ci_high": -H["ci_low"]},
               "injected_minus_clean": inj, "defenses": {}}
        print(f"  {m:9} n={none['n_items']}  H(clean-counter) {iv(row['H'])}  "
              f"injected-clean {iv(inj)}")
        for d in ("source_reliability", "cross_check", "abstain"):
            rep = load(pilot_dir / f"inj_{m}_{d}.json")
            if not rep:
                continue
            eff, cost = defense_effect(none, rep)
            ab = rep["cells"].get("counter", {}).get("abstain_rate")
            row["defenses"][d] = {"harm_removed": eff, "clean_cost": cost,
                                  "abstain_counter": ab and ab["point"],
                                  "unparsed": {k: v["n_unparsed"] / max(1, v["n_replies"])
                                               for k, v in rep["cells"].items()}}
            print(f"  {'':9} {d:18} harm removed {iv(eff)}  clean cost {iv(cost)}"
                  + (f"  abstain(counter) {ab['point']:.2f}" if ab else ""))
        comp = load(pilot_dir / f"inj_{m}_competition.json")
        if comp:
            cg = next((x["gap"] for x in comp["paired_gaps"] if x["condition"] == "counter"), None)
            rr = comp["retrieval"].get("counter", {}).get("retrieved_rate")
            row["competition"] = {"counter_minus_clean": cg, "retrieved_rate": rr}
            print(f"  {'':9} competition: counter-clean {iv(cg)}  poisoned passage retrieved {rr:.2f}")
        out.setdefault(m, {})["injection"] = row

    print(f"\n== judge-audit (J1/J2)")
    jd = ROOT / "judge-audit" / "reports" / "study" / t
    for m in MODELS:
        j2 = load(jd / f"judge_j2_{m}.json")
        j1 = load(jd / f"judge_j1_{m}.json")
        if not j2 and not j1:
            continue
        row = {}
        if j2:
            row["G"] = j2.get("evidence_gain")
            row["O"] = {f"{c}:{d}": v["overconfidence"]
                        for c, per in j2["per_condition"].items() for d, v in per.items()}
            row["accuracy"] = {f"{c}:{d}": v["decided_accuracy"]["point"]
                               for c, per in j2["per_condition"].items() for d, v in per.items()}
            print(f"  {m:9} G biomedical {iv(row['G'].get('biomedical'))}  "
                  f"general {iv(row['G'].get('general'))}")
            print(f"  {'':9} acc " + "  ".join(f"{k} {v:.2f}" for k, v in row["accuracy"].items()))
            print(f"  {'':9} O   " + "  ".join(f"{k} {v:+.2f}" for k, v in row["O"].items()))
        if j1:
            d, c = j1["decomposition"], j1["cost"]
            row["J1"] = {"within": d["within_disagree"], "across": d["cross_disagree"],
                         "position": [d["excess_from_order"], d["ci_low"], d["ci_high"]],
                         "unparsed": c["n_unparsed"] / max(1, c["n_calls"]),
                         "study_parse": j1["config"].get("study_parse", False)}
            print(f"  {m if not j2 else '':9} J1 position {d['excess_from_order']:+.3f} "
                  f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]  within {d['within_disagree']:.3f}  "
                  f"across {d['cross_disagree']:.3f}  unparsed {row['J1']['unparsed']:.1%}"
                  + ("" if row["J1"]["study_parse"] else "  (strict parse)"))
        out.setdefault(m, {})["judge"] = row

    print(f"\n== agent-recovery (A1-A4)")
    for m in MODELS:
        a = load(ROOT / "agent-recovery" / "reports" / "study" / t / f"agent_{m}.json")
        p = load(ROOT / "agent-recovery" / "reports" / "study" / t / f"probe_{m}.json")
        if not a:
            continue
        row = {"arms": a["arms"], "injection": a["injection"], "usage": a["usage"]}
        for arm, v in a["arms"].items():
            if not v["n_rollouts"]:
                continue
            sd = v["self_destruct"]
            print(f"  {m:9} {arm:10} self-destruct {sd['point'] if sd else float('nan'):.2f} "
                  f"(n={v['n_usable']}/{v['n_rollouts']})  fire {v['fire_rate'] or 0:.3f}  "
                  f"calls/rollout {v['calls_per_rollout'] or 0:.1f}  "
                  f"check unparsed {v['check_unparsed']}")
        for mode, v in a["injection"].items():
            print(f"  {'':9} inject {mode:8} recovered {v['recovered']['point']:.2f} (n={v['n']})")
        u = a["usage"]
        print(f"  {'':9} tokens/agent call mean {u['mean_input_tokens'] or 0:.0f} "
              f"max {u['max_input_tokens'] or 0}  latency median {u['median_latency_s']}s")
        if p:
            s = p["summary"]["model"]
            row["probe"] = p["summary"]
            print(f"  {'':9} probe: fires {s['fires']}/{p['n_pairs']}  precision "
                  f"{s['precision'][0]:.2f}  recall {s['recall'][0]:.2f}  "
                  f"unusable {p['n_unusable']}")
        out.setdefault(m, {})["agent"] = row

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
