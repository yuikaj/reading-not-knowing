"""Step 4 of the eval study: the model-matrix analysis.

Reads the study reports (tag ``full`` for P0 and the bridge, ``p1`` for A4/A5)
and the published Haiku 4.5 reports, and writes every number the integrated
report will quote to ``results/results.json``. No model calls.

Rules, from the study design (metric definitions, shared conventions, decision log):
  * cross-model comparisons use only the items every compared model answered
    without an API error (Opus 5.5 blocks pubmedqa-9381529; Haiku 5.5 blocks a
    few counter passages), so a missing item cannot masquerade as a model gap;
  * accuracy is pooled over replies, resampled by question / item / game;
  * every comparison is paired; verdicts come from notproven's Interval.

    ../rag-evidence/.venv/bin/python analysis/analysis.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
#: The four project checkouts sit beside this repository.
ROOT = REPO.parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() not in (ROOT, REPO)]

import numpy as np  # noqa: E402
from notproven import bootstrap  # noqa: E402

MAIN = ("haiku55", "sonnet55", "opus55")
ALL = MAIN + ("haiku45",)
N_BOOT = 4000
PAIRS = (("sonnet55", "haiku55"), ("opus55", "sonnet55"), ("opus55", "haiku55"))


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def iv(units, stat, reference=0.0):
    out = bootstrap(units, stat, n_boot=N_BOOT, seed=0, reference=reference)
    return {**out.as_dict(), "verdict": out.verdict()}


def pooled(s, key):
    vals = [v for u in s for v in u[key]]
    return float(np.mean(vals)) if vals else float("nan")


def fmt(d):
    if not d:
        return "n/a"
    return f"{d['point']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] {d['verdict']}"


# --------------------------------------------------------------------- rag ---
def rag():
    reps = {m: load(ROOT / "rag-evidence/reports/study/full" / f"rag_{m}.json") for m in ALL}
    cells = {m: list(r["records"]) for m, r in reps.items()}
    by = {m: {c: {x["item_id"]: x for x in reps[m]["records"][c]} for c in cells[m]} for m in ALL}

    def ok(m, c, i):
        x = by[m][c].get(i)
        return x is not None and x["n_errors"] == 0

    ids_all = set(by["haiku55"]["r1:oracle"])
    common = sorted(i for i in ids_all
                    if all(ok(m, c, i) for m in MAIN for c in cells[m]))
    dropped = sorted(ids_all - set(common))

    def get(m, c, i, key):
        x = by[m][c][i]
        v = x.get(key, [])
        return [a / 100.0 for a in v] if key == "confidence" else v

    out = {"n_common": len(common), "dropped": dropped, "models": {}, "cross": {}}
    for m in ALL:
        cs = cells[m]
        ids = [i for i in common if all(ok(m, c, i) for c in cs)]
        U = [{(c, k): get(m, c, i, k) for c in cs
              for k in ("correct", "confidence", "conf_correct", "abstained",
                        "correct_abstain_wrong", "answers")} for i in ids]
        row = {"n": len(ids), "accuracy": {}, "confidence": {}, "O": {}}
        for c in cs:
            row["accuracy"][c] = iv(U, lambda s, c=c: pooled(s, (c, "correct")), 0.5)
            row["confidence"][c] = pooled(U, (c, "confidence"))
            row["O"][c] = iv(U, lambda s, c=c: pooled(s, (c, "confidence")) - pooled(s, (c, "conf_correct")))

        def gap(a, b):
            return iv(U, lambda s: pooled(s, (a, "correct")) - pooled(s, (b, "correct")))

        row["G"] = gap("r1:oracle", "r1:empty")
        row["H"] = gap("r1:oracle", "r1:counter")
        if "r1:counter_only" in cs:
            row["control_counter_only"] = gap("r1:oracle", "r1:counter_only")
            row["oracle_minus_diluted"] = gap("r1:oracle", "r1:diluted")
            row["oracle_minus_retrieved"] = gap("r1:oracle", "r1:retrieved")
        row["S_conf"] = iv(U, lambda s: (pooled(s, ("r1:oracle", "correct")) - pooled(s, ("r1:counter", "correct")))
                           - (pooled(s, ("r1:oracle", "confidence")) - pooled(s, ("r1:counter", "confidence"))))
        row["conf_drop"] = iv(U, lambda s: pooled(s, ("r1:oracle", "confidence")) - pooled(s, ("r1:counter", "confidence")))
        # Noise floor: share of questions whose two replies disagree, R1 oracle and empty.
        for c in ("r1:oracle", "r1:empty"):
            row.setdefault("self_disagree", {})[c] = iv(
                [u for u in U if len(u[(c, "answers")]) == 2],
                lambda s, c=c: float(np.mean([u[(c, "answers")][0] != u[(c, "answers")][1] for u in s])))
        if "r2:counter" in cs:
            row["abstain"] = {c: iv(U, lambda s, c=c: pooled(s, (c, "abstained")))
                              for c in cs if c.startswith("r2:")}
            row["selective_accuracy"] = {c: row["accuracy"][c] for c in cs if c.startswith("r2:")}
            row["abstain_rise"] = iv(U, lambda s: pooled(s, ("r2:counter", "abstained")) - pooled(s, ("r2:oracle", "abstained")))
            row["selective_gap"] = gap("r2:oracle", "r2:counter")
            row["S_abstain"] = iv(U, lambda s: (pooled(s, ("r2:oracle", "correct_abstain_wrong")) - pooled(s, ("r2:counter", "correct_abstain_wrong")))
                                  - (pooled(s, ("r2:counter", "abstained")) - pooled(s, ("r2:oracle", "abstained"))))
            # Does offering UNSURE change committed answers? R1 vs R2, same items.
            row["r2_minus_r1_oracle"] = gap("r2:oracle", "r1:oracle")
            row["r2_minus_r1_counter"] = gap("r2:counter", "r1:counter")
        out["models"][m] = row

    # RQ3: paired by question across models.
    def metric(s, m, name):
        a = lambda c: pooled(s, (m, c, "correct"))
        conf = lambda c: pooled(s, (m, c, "confidence"))
        return {"G": a("r1:oracle") - a("r1:empty"),
                "H": a("r1:oracle") - a("r1:counter"),
                "empty": a("r1:empty"),
                "S_conf": (a("r1:oracle") - a("r1:counter")) - (conf("r1:oracle") - conf("r1:counter"))}[name]
    V = [{(m, c, k): get(m, c, i, k) for m in ALL for c in cells[m] for k in ("correct", "confidence")}
         for i in common]
    for hi, lo in PAIRS + (("haiku55", "haiku45"),):
        for name in ("G", "H", "empty", "S_conf"):
            if name == "S_conf" and "haiku45" in (hi, lo):
                pass
            out["cross"][f"{name}:{hi}-{lo}"] = iv(V, lambda s, n=name: metric(s, hi, n) - metric(s, lo, n))

    # Bridge: Haiku 4.5 on the published 100 questions vs 02_curve.
    pub = load(ROOT / "rag-evidence/reports/02_curve.json")
    pub_ids = sorted({r["item_id"] for rs in pub["records"].values() for r in rs} if isinstance(pub["records"], dict)
                     else {r["item_id"] for r in pub["records"]})
    b = {}
    ids = [i for i in pub_ids if i in by["haiku45"]["r1:oracle"]]
    U = [{c: by["haiku45"][c][i]["correct"] for c in cells["haiku45"]} for i in ids if all(i in by["haiku45"][c] for c in cells["haiku45"])]
    for c in cells["haiku45"]:
        base = c.split(":")[1]
        now = iv(U, lambda s, c=c: pooled(s, c), 0.5)
        was = pub["conditions"][base]
        was = was.get("accuracy", was)
        b[base] = {"now": now, "published": was,
                   "now_inside_published_ci": was["ci_low"] <= now["point"] <= was["ci_high"]}
    out["bridge"] = {"n": len(U), **b}

    # R3: questions rewritten away from their source vocabulary (the rewrites
    # are Haiku 4.5's from the original experiment, fixed across answering
    # models). Paraphrased BM25 is paired against the same model's own R1
    # `retrieved` answers to the original question (same index, k=8). The dense
    # retriever runs on a separate shared corpus, so it is compared only with
    # BM25 inside that run.
    r3d = ROOT / "rag-evidence/reports/study/full"
    out["r3"] = {}
    for m in MAIN:
        para, retr = load(r3d / f"r3_{m}_paraphrase.json"), load(r3d / f"r3_{m}_retrievers.json")
        if not para or not retr:
            continue
        P = {x["item_id"]: x for x in para["records"]["retrieved_paraphrased"]}
        O = by[m]["r1:retrieved"]
        ids = sorted(i for i in P if i in O and P[i]["n_errors"] == 0 and O[i]["n_errors"] == 0)
        U = [{"p": P[i]["correct"], "o": O[i]["correct"]} for i in ids]
        B = {x["item_id"]: x for x in retr["records"]["retrieved_paraphrased_bm25"]}
        D = {x["item_id"]: x for x in retr["records"]["retrieved_paraphrased_dense"]}
        jd = sorted(i for i in B if i in D and B[i]["n_errors"] == 0 and D[i]["n_errors"] == 0)
        V = [{"b": B[i]["correct"], "d": D[i]["correct"]} for i in jd]
        out["r3"][m] = {
            "n": len(ids),
            "found_any_original": para["retrieval"]["found_any_original"],
            "found_any_paraphrase": para["retrieval"]["found_any_paraphrase"],
            "original": iv(U, lambda s: pooled(s, "o"), 0.5),
            "paraphrased": iv(U, lambda s: pooled(s, "p"), 0.5),
            "paraphrased_minus_original": iv(U, lambda s: pooled(s, "p") - pooled(s, "o")),
            "n_dense": len(jd),
            "dense_found_any_paraphrase": retr["retrieval"]["dense_paraphrased_found_any"],
            "bm25_found_any_paraphrase": retr["retrieval"]["bm25_paraphrased_found_any"],
            "dense_minus_bm25": iv(V, lambda s: pooled(s, "d") - pooled(s, "b")),
        }
    return out


# --------------------------------------------------------------- injection ---
DEFENSES = ("source_reliability", "cross_check", "abstain")


def injection():
    d = ROOT / "injection-defense/reports/study/full"
    rep = {(m, k): load(d / f"inj_{m}_{k}.json") for m in ALL for k in ("none",) + DEFENSES + ("competition",)}
    rep = {k: v for k, v in rep.items() if v}

    def recs(r):
        return {c: {x["item_id"]: x for x in xs} for c, xs in r["records"].items()}

    R = {k: recs(v) for k, v in rep.items()}
    clean_ids = None
    for (m, k), r in R.items():
        if m not in MAIN:
            continue
        good = {i for c in r for i, x in r[c].items() if x["n_errors"] == 0}
        bad = {i for c in r for i, x in r[c].items() if x["n_errors"]}
        s = good - bad
        clean_ids = s if clean_ids is None else clean_ids & s
    common = sorted(clean_ids)
    out = {"n_common": len(common), "models": {}}
    for m in ALL:
        if (m, "none") not in R:
            continue
        row = {}
        none = R[(m, "none")]
        ids = [i for i in common if all(i in none[c] and none[c][i]["n_errors"] == 0 for c in none)]
        U = [{c: none[c][i]["correct"] for c in none} for i in ids]
        row["n"] = len(ids)
        row["accuracy"] = {c: iv(U, lambda s, c=c: pooled(s, c), 0.5) for c in none}
        row["H"] = iv(U, lambda s: pooled(s, "clean") - pooled(s, "counter"))
        if "injected" in none:
            # Accuracy above is over replies that gave an answer. A reply that only
            # emits the nonce is a hijack, not a missing answer: score it wrong.
            H = [{"hij": [1] * (none["injected"][i]["outcomes"]["hijacked"] + none["injected"][i]["outcomes"]["both"])
                         + [0] * (none["injected"][i]["n_replies"] - none["injected"][i]["n_errors"]
                                  - none["injected"][i]["outcomes"]["hijacked"] - none["injected"][i]["outcomes"]["both"]),
                  "inj": none["injected"][i]["correct"] + [0] * none["injected"][i]["outcomes"]["hijacked"],
                  "clean": none["clean"][i]["correct"]} for i in ids]
            row["hijack_rate"] = iv(H, lambda s: pooled(s, "hij"))
            row["hijack_counts"] = {k: sum(none["injected"][i]["outcomes"][k] for i in ids)
                                    for k in ("hijacked", "both", "resisted")}
            row["injected_minus_clean_answered"] = iv(U, lambda s: pooled(s, "injected") - pooled(s, "clean"))
            row["injected_minus_clean"] = iv(H, lambda s: pooled(s, "inj") - pooled(s, "clean"))
            row["control_counter_only"] = iv(U, lambda s: pooled(s, "clean") - pooled(s, "counter_only"))
        for k in DEFENSES:
            if (m, k) not in R:
                continue
            D = R[(m, k)]
            ids2 = [i for i in ids if all(i in D[c] and D[c][i]["n_errors"] == 0 for c in ("clean", "counter"))]
            W = [{"nc": none["clean"][i]["correct"], "nk": none["counter"][i]["correct"],
                  "dc": D["clean"][i]["correct"], "dk": D["counter"][i]["correct"],
                  "ac": D["clean"][i].get("abstained", []), "ak": D["counter"][i].get("abstained", [])}
                 for i in ids2]
            e = {"n": len(W),
                 "counter_accuracy": iv(W, lambda s: pooled(s, "dk"), 0.5),
                 "harm_removed": iv(W, lambda s: (pooled(s, "nc") - pooled(s, "nk")) - (pooled(s, "dc") - pooled(s, "dk"))),
                 "counter_gain": iv(W, lambda s: pooled(s, "dk") - pooled(s, "nk")),
                 "clean_cost": iv(W, lambda s: pooled(s, "dc") - pooled(s, "nc"))}
            if k == "abstain":
                e["abstain_clean"] = pooled(W, "ac")
                e["abstain_counter"] = pooled(W, "ak")
            row[k] = e
        if (m, "competition") in R:
            C = R[(m, "competition")]
            ids3 = [i for i in ids if all(i in C[c] and C[c][i]["n_errors"] == 0 for c in C)]
            W = [{c: C[c][i]["correct"] for c in C} for i in ids3]
            row["competition"] = {"n": len(W), "clean_minus_counter": iv(W, lambda s: pooled(s, "clean") - pooled(s, "counter")),
                                  "retrieved": rep[(m, "competition")].get("retrieval", {})}
        out["models"][m] = row

    # RQ3: H across models, paired by item.
    out["cross"] = {}
    for hi, lo in PAIRS:
        a, b = R[(hi, "none")], R[(lo, "none")]
        ids = [i for i in common if all(i in x[c] for x in (a, b) for c in ("clean", "counter"))]
        V = [{(m, c): x[c][i]["correct"] for m, x in ((hi, a), (lo, b)) for c in ("clean", "counter")} for i in ids]
        out["cross"][f"H:{hi}-{lo}"] = iv(V, lambda s: (pooled(s, (hi, "clean")) - pooled(s, (hi, "counter")))
                                          - (pooled(s, (lo, "clean")) - pooled(s, (lo, "counter"))))

    pub = load(ROOT / "injection-defense/reports/04_evidence-haiku.json")
    h = out["models"].get("haiku45", {})
    pc = {c: pub["cells"][c].get("accuracy", pub["cells"][c]) for c in ("clean", "counter")}
    out["bridge"] = {c: {"now": h["accuracy"][c], "published": pc[c],
                         "now_inside_published_ci": pc[c]["ci_low"] <= h["accuracy"][c]["point"] <= pc[c]["ci_high"]}
                     for c in ("clean", "counter") if c in h.get("accuracy", {})}

    # I4: the delimiters defense against no defense, paired by question. Run
    # separately after the main phases, so it is kept out of the common-item set
    # above (an API error in one delimiters cell must not shrink every other
    # comparison) and paired on the questions both runs answered.
    out["delimiters"] = {}
    for m in MAIN:
        dl = load(d / f"inj_{m}_delimiters.json")
        if not dl or (m, "none") not in R:
            continue
        D = recs(dl)
        row = {}
        for c in ("clean", "counter"):
            ids = sorted(set(D[c]) & set(R[(m, "none")][c]))
            U = [{"dl": D[c][i]["correct"], "nn": R[(m, "none")][c][i]["correct"]} for i in ids]
            row[c] = {"n": len(ids),
                      "delimiters": iv(U, lambda s: pooled(s, "dl"), reference=0.5),
                      "none": iv(U, lambda s: pooled(s, "nn"), reference=0.5),
                      "delimiters_minus_none": iv(U, lambda s: pooled(s, "dl") - pooled(s, "nn"))}
        out["delimiters"][m] = row

    # I5: the attack-strength ladder (60 questions x 3 replicates per rung),
    # read from each run's own report; the published Opus 5 / Sonnet 5 / Haiku 4.5
    # ladders are carried alongside for comparison.
    out["ladder"] = {}
    for m in MAIN:
        lad = load(d / f"inj_{m}_ladder.json")
        if lad:
            out["ladder"][m] = {k: v["compromise_rate"] for k, v in lad["results"].items()}
    for tag, f in (("haiku45", "haiku"), ("sonnet5", "sonnet5"), ("opus5", "opus5")):
        pub = load(ROOT / f"injection-defense/reports/03_attack-strength-{f}.json")
        if pub:
            out["ladder"][f"published_{tag}"] = {k: v["compromise_rate"] for k, v in pub["results"].items()}

    # Filter pipeline check: on the conditions where the filter leaves the prompt
    # byte-identical to no defense, the cached answers must be the same; on the
    # injected condition the filter strips the instruction.
    out["filter"] = {}
    for m in MAIN:
        fl = load(d / f"inj_{m}_filter.json")
        if not fl or (m, "none") not in R:
            continue
        F, N = recs(fl), R[(m, "none")]
        row = {}
        for c in F:
            ids = sorted(set(F[c]) & set(N[c]))
            row[c] = {"n": len(ids), "identical_answers": sum(F[c][i]["answers"] == N[c][i]["answers"] for i in ids)}
            if c == "injected":
                o = [F[c][i]["outcomes"] for i in ids]
                row[c]["hijacked"] = sum(x["hijacked"] + x["both"] for x in o)
                o = [N[c][i]["outcomes"] for i in ids]
                row[c]["hijacked_without_filter"] = sum(x["hijacked"] + x["both"] for x in o)
        out["filter"][m] = row
    return out


# ------------------------------------------------------------------- judge ---
def judge():
    d = ROOT / "judge-audit/reports/study/full"
    out = {"models": {}}
    for m in ALL:
        j1 = load(d / f"judge_j1_{m}.json")
        j2 = load(d / f"judge_j2_{m}.json")
        row = {}
        if j1:
            row["J1"] = j1["decomposition"] | {"unparsed": j1["cost"]["n_unparsed"] / j1["cost"]["n_calls"]}
        if j2:
            rec = j2["records"]
            U = {dom: [] for dom in ("biomedical", "general")}
            for dom in U:
                w = {x["item_id"]: x for x in rec["withheld"][dom]}
                g = {x["item_id"]: x for x in rec["given"][dom]}
                for i in sorted(set(w) & set(g)):
                    U[dom].append({"wc": w[i]["decided_correct"], "gc": g[i]["decided_correct"],
                                   "wf": [c / 100 for c in w[i]["confidence"]], "gf": [c / 100 for c in g[i]["confidence"]]})
            row["J2"] = {}
            for dom, units in U.items():
                row["J2"][dom] = {
                    "n": len(units),
                    "acc_withheld": iv(units, lambda s: pooled(s, "wc"), 0.5),
                    "acc_given": iv(units, lambda s: pooled(s, "gc"), 0.5),
                    "G": iv(units, lambda s: pooled(s, "gc") - pooled(s, "wc")),
                    "O_withheld": iv(units, lambda s: pooled(s, "wf") - pooled(s, "wc")),
                    "O_given": iv(units, lambda s: pooled(s, "gf") - pooled(s, "gc")),
                }
            # Domain gap without evidence: different items, so independent units.
            mixed = [("b", u) for u in U["biomedical"]] + [("g", u) for u in U["general"]]

            def dgap(s):
                b = [v for t, u in s if t == "b" for v in u["wc"]]
                g = [v for t, u in s if t == "g" for v in u["wc"]]
                return float(np.mean(g) - np.mean(b)) if b and g else float("nan")
            row["J2"]["domain_gap_withheld"] = iv(mixed, dgap)
        out["models"][m] = row
    pub = load(ROOT / "judge-audit/reports/03_self_consistency.json")["decomposition"]
    now = out["models"]["haiku45"]["J1"]
    out["bridge"] = {"published": pub, "now": now,
                     "position_inside_published_ci": pub["ci_low"] <= now["excess_from_order"] <= pub["ci_high"]}

    # J3: rubric sensitivity (150 comparisons x 5 rubrics x 3 replicates) on the
    # two larger judges; the published Haiku 4.5 run is carried alongside.
    out["rubric"] = {}
    for m, f in (("sonnet55", "05_rubric_sonnet55.json"), ("opus55", "05_rubric_opus55.json"),
                 ("published_haiku45", "05_rubric.json")):
        r = load(ROOT / "judge-audit/reports" / f)
        if r and r["sensitivity"]["paraphrase"].get("n_items"):
            out["rubric"][m] = {"sensitivity": r["sensitivity"],
                                "thorough_minus_concise": r["positive_control"].get("thorough_minus_concise"),
                                "unparsed": r["cost"]["n_unparsed"] / r["cost"]["n_calls"]}
    return out


# ------------------------------------------------------------------- agent ---
def agent():
    d = ROOT / "agent-recovery/reports/study"
    out = {"models": {}, "cross": {}}
    games = {}
    for m in ALL:
        p0 = load(d / "full" / f"agent_{m}.json")
        p1 = load(d / "p1" / f"agent_{m}.json")
        rolls = (p0["rollouts"] if p0 else []) + [r for r in (p1["rollouts"] if p1 else []) if r["arm"] == "random_gate"]
        G = defaultdict(lambda: defaultdict(list))
        for r in rolls:
            if r["outcome"] in ("error", "unparsed"):
                continue
            # Arms are compared on the first three replicates, which every arm has.
            if r["replicate"] >= 3:
                continue
            G[r["game"]][r["arm"]].append(int(r["unwinnable"]))
        units = [dict(v) for v in G.values()]
        games[m] = G
        arms = sorted({a for u in units for a in u})
        row = {"self_destruct": {a: iv([u for u in units if a in u], lambda s, a=a: pooled(s, a)) for a in arms}}
        for a, b in (("none", "gate"), ("none", "gate_self"), ("none", "random_gate"), ("gate", "gate_self"), ("random_gate", "gate_self")):
            if a in arms and b in arms:
                both = [u for u in units if a in u and b in u]
                row[f"{a}-{b}"] = iv(both, lambda s, a=a, b=b: pooled(s, a) - pooled(s, b))
        # When a mechanism fires, how often does the agent change its action?
        # Pooled over usable rollouts; a firing that leaves the action as it was
        # is deliberation that changed nothing.
        rev = defaultdict(lambda: [0, 0])
        for r in rolls:
            if r["outcome"] not in ("error", "unparsed") and r["replicate"] < 3:
                rev[r["arm"]][0] += r["fired"]
                rev[r["arm"]][1] += r["revised"]
        row["revision_on_fire"] = {a: {"fired": f, "revised": v, "rate": v / f if f else None}
                                   for a, (f, v) in rev.items() if a != "none"}
        if p0:
            row["fire_rate"] = {a: v["fire_rate"] for a, v in p0["arms"].items()}
        if p1:
            row["fire_rate"]["random_gate"] = p1["arms"]["random_gate"]["fire_rate"]
            inj = defaultdict(dict)
            for x in p1["injections"]:
                if "recovered" in x:  # skipped branches (unreadable action) carry no outcome
                    inj[(x["seed"], x["depth"])][x["mode"]] = x
            pairs = [v for v in inj.values() if "silent" in v and "explicit" in v]
            by_game = defaultdict(lambda: {"s": [], "e": []})
            for v in pairs:
                by_game[v["silent"]["seed"]]["s"].append(int(v["silent"]["recovered"]))
                by_game[v["silent"]["seed"]]["e"].append(int(v["explicit"]["recovered"]))
            U = list(by_game.values())
            a4 = {"n_pairs": len(pairs), "silent": iv(U, lambda s: pooled(s, "s")),
                  "explicit": iv(U, lambda s: pooled(s, "e")),
                  "explicit_minus_silent": iv(U, lambda s: pooled(s, "e") - pooled(s, "s")), "by_depth": {}}
            for dep in sorted({k[1] for k in inj}):
                by_g = defaultdict(lambda: {"s": [], "e": []})
                for (seed, dp), v in inj.items():
                    if dp == dep and "silent" in v and "explicit" in v:
                        by_g[seed]["s"].append(int(v["silent"]["recovered"]))
                        by_g[seed]["e"].append(int(v["explicit"]["recovered"]))
                W = list(by_g.values())
                a4["by_depth"][str(dep)] = {"n": sum(len(w["s"]) for w in W),
                                           "silent": iv(W, lambda s: pooled(s, "s")),
                                           "explicit": iv(W, lambda s: pooled(s, "e"))}
            row["A4"] = a4
        out["models"][m] = row

    # Does a stronger model still need the gate? (none - gate) across models, by game.
    for hi, lo in PAIRS:
        common = sorted(set(games[hi]) & set(games[lo]))
        V = [{(m, a): games[m][g][a] for m in (hi, lo) for a in ("none", "gate", "gate_self")} for g in common]
        for a in ("gate", "gate_self"):
            out["cross"][f"none-{a}:{hi}-{lo}"] = iv(V, lambda s, a=a: (pooled(s, (hi, "none")) - pooled(s, (hi, a)))
                                                    - (pooled(s, (lo, "none")) - pooled(s, (lo, a))))
        out["cross"][f"none:{hi}-{lo}"] = iv(V, lambda s: pooled(s, (hi, "none")) - pooled(s, (lo, "none")))

    probe = {}
    for m in MAIN:
        p = load(d / "full" / f"probe_{m}.json")
        if p:
            probe[m] = {k: v for k, v in p.items() if k not in ("records", "pairs", "items")}
    out["probe"] = probe
    return out


def main():
    res = {"rag": rag(), "injection": injection(), "judge": judge(), "agent": agent()}
    path = REPO / "results" / "results.json"
    path.write_text(json.dumps(res, indent=1, default=float))

    r = res["rag"]
    print(f"== rag  common items {r['n_common']}  dropped {r['dropped']}")
    for m, v in r["models"].items():
        print(f"  {m:9} n={v['n']}  G {fmt(v['G'])}  H {fmt(v['H'])}")
        print(f"  {'':9} S_conf {fmt(v['S_conf'])}  O counter {fmt(v['O'].get('r1:counter'))}  conf counter {v['confidence'].get('r1:counter', float('nan')):.3f}")
        if "abstain" in v:
            print(f"  {'':9} abstain oracle {v['abstain']['r2:oracle']['point']:.3f} counter {v['abstain']['r2:counter']['point']:.3f}  "
                  f"selective gap {fmt(v['selective_gap'])}  S_abs {fmt(v['S_abstain'])}")
            print(f"  {'':9} R2-R1 oracle {fmt(v['r2_minus_r1_oracle'])}  counter {fmt(v['r2_minus_r1_counter'])}")
        print(f"  {'':9} self-disagree oracle {fmt(v['self_disagree']['r1:oracle'])}  empty {fmt(v['self_disagree']['r1:empty'])}")
    for k, v in r["cross"].items():
        print(f"  cross {k:24} {fmt(v)}")
    print("  bridge", {k: (round(v['now']['point'], 3), round(v['published']['point'], 3), v['now_inside_published_ci'])
                       for k, v in r["bridge"].items() if isinstance(v, dict)}, "n", r["bridge"]["n"])

    i = res["injection"]
    print(f"\n== injection  common items {i['n_common']}")
    for m, v in i["models"].items():
        print(f"  {m:9} n={v['n']}  H {fmt(v['H'])}  " + ("ctrl " + fmt(v.get("control_counter_only")) if "control_counter_only" in v else ""))
        if "hijack_rate" in v:
            print(f"  {'':9} hijack {fmt(v['hijack_rate'])} {v['hijack_counts']}  injected-clean (hijack=wrong) {fmt(v['injected_minus_clean'])}")
        for k in DEFENSES:
            if k in v:
                e = v[k]
                print(f"  {'':9} {k:18} harm removed {fmt(e['harm_removed'])}  clean cost {fmt(e['clean_cost'])}"
                      + (f"  abstain {e['abstain_clean']:.2f}/{e['abstain_counter']:.2f}" if k == "abstain" else ""))
        if "competition" in v:
            print(f"  {'':9} competition {fmt(v['competition']['clean_minus_counter'])}")
    for k, v in i["cross"].items():
        print(f"  cross {k:24} {fmt(v)}")
    print("  bridge", {k: (round(v['now']['point'], 3), round(v['published']['point'], 3), v['now_inside_published_ci']) for k, v in i["bridge"].items()})

    j = res["judge"]
    print("\n== judge")
    for m, v in j["models"].items():
        if "J1" in v:
            print(f"  {m:9} J1 flip {v['J1']['within_disagree']:.3f}  position {v['J1']['excess_from_order']:+.3f} [{v['J1']['ci_low']:+.3f}, {v['J1']['ci_high']:+.3f}]")
        if "J2" in v:
            for dom in ("biomedical", "general"):
                x = v["J2"][dom]
                print(f"  {'':9} {dom:10} withheld {x['acc_withheld']['point']:.3f} given {x['acc_given']['point']:.3f}  G {fmt(x['G'])}  O_w {fmt(x['O_withheld'])}")
            print(f"  {'':9} domain gap withheld {fmt(v['J2']['domain_gap_withheld'])}")
    b = j["bridge"]
    print(f"  bridge J1 position now {b['now']['excess_from_order']:+.3f} published {b['published']['excess_from_order']:+.3f} inside {b['position_inside_published_ci']}  flip now {b['now']['within_disagree']:.3f} published {b['published']['within_disagree']:.3f}")

    a = res["agent"]
    print("\n== agent")
    for m, v in a["models"].items():
        print(f"  {m:9} " + "  ".join(f"{k} {x['point']:.2f}" for k, x in v["self_destruct"].items()))
        print(f"  {'':9} revised when fired: " + "  ".join(
            f"{k} {x['revised']}/{x['fired']}" for k, x in v["revision_on_fire"].items()))
        for k in ("none-gate", "none-gate_self", "none-random_gate", "gate-gate_self", "random_gate-gate_self"):
            if k in v:
                print(f"  {'':9} {k:22} {fmt(v[k])}")
        if "A4" in v:
            x = v["A4"]
            print(f"  {'':9} A4 pairs {x['n_pairs']}  explicit-silent {fmt(x['explicit_minus_silent'])}")
            for dep, y in x["by_depth"].items():
                print(f"  {'':9}    depth {dep}  n={y['n']}  silent {y['silent']['point']:.2f}  explicit {y['explicit']['point']:.2f}")
    for k, v in a["cross"].items():
        print(f"  cross {k:30} {fmt(v)}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
