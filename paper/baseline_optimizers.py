"""Conventional optimizer baselines for the WDR5 docking task.

Runs a genetic algorithm and a random-mutation control against the same AutoDock
Vina oracle, from the same seed molecule, under the same budget of 20 oracle
calls per run that dZiner was given. Mutations act on SELFIES strings, so every
proposal is a syntactically valid molecule.

Usage: python baseline_optimizers.py [n_runs] [budget]
"""

import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import selfies as sf
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SEED_SMILES = "CN1CCN(C2=C(NC(C3=CC=CC=C3Cl)=O)C=C([N+]([O-])=O)C=C2)CC1"
SEED_SCORE = -6.9                            # on this Vina build, see README
OUT = Path(__file__).parent / "results" / "baselines"


TARGET_SRC = Path(__file__).parents[1] / "dziner" / "surrogates" / "docking"


def ensure_target():
    """Install the WDR5 receptor into dockstring, which does not ship with it."""
    import shutil

    import dockstring
    dest = Path(dockstring.__file__).parent / "resources" / "targets"
    for name in ("WDR5_target.pdbqt", "WDR5_conf.txt"):
        if not (dest / name).exists():
            shutil.copy(TARGET_SRC / name, dest / name)


def dock(smiles):
    """Score one molecule with the same target used in the paper."""
    ensure_target()
    from dockstring import load_target
    try:
        score, _ = load_target("WDR5").dock(smiles, num_cpus=1)
        return score
    except Exception as exc:
        print(f"  dock failed for {smiles}: {type(exc).__name__}: {exc}", flush=True)
        return None


def dock_batch(smiles_list, workers=8):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(dock, smiles_list))


def mutate(smiles, rng, alphabet):
    """Replace, insert or delete one SELFIES token."""
    tokens = list(sf.split_selfies(sf.encoder(smiles)))
    if not tokens:
        return None
    op = rng.choice(["replace", "insert", "delete"])
    i = rng.randrange(len(tokens))
    if op == "replace":
        tokens[i] = rng.choice(alphabet)
    elif op == "insert":
        tokens.insert(i, rng.choice(alphabet))
    elif len(tokens) > 2:
        tokens.pop(i)
    try:
        smi = sf.decoder("".join(tokens))
    except Exception:
        return None
    mol = Chem.MolFromSmiles(smi) if smi else None
    return Chem.MolToSmiles(mol) if mol else None


def crossover(a, b, rng):
    """Single-point crossover on the SELFIES token sequences of two parents."""
    try:
        ta = list(sf.split_selfies(sf.encoder(a)))
        tb = list(sf.split_selfies(sf.encoder(b)))
    except Exception:
        return None
    if len(ta) < 2 or len(tb) < 2:
        return None
    child = ta[: rng.randrange(1, len(ta))] + tb[rng.randrange(1, len(tb)) :]
    try:
        smi = sf.decoder("".join(child))
    except Exception:
        return None
    mol = Chem.MolFromSmiles(smi) if smi else None
    return Chem.MolToSmiles(mol) if mol else None


def is_dockable(smiles):
    """Screen out molecules the oracle would reject, without spending a call.

    Radicals and molecules that cannot be embedded in 3D are rejected by
    dockstring before Vina runs, so a competent GA would filter them locally
    rather than waste budget on them.
    """
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return False
    mol = Chem.AddHs(mol)
    return AllChem.EmbedMolecule(mol, maxAttempts=100, randomSeed=0xF00D) == 0


def propose(parents, n, rng, alphabet):
    """Draw n distinct proposals from the current parents."""
    out, guard = [], 0
    while len(out) < n and guard < 400:
        guard += 1
        if len(parents) > 1 and rng.random() < 0.3:
            child = crossover(rng.choice(parents), rng.choice(parents), rng)
        else:
            child = mutate(rng.choice(parents), rng, alphabet)
        if child and child not in out and is_dockable(child):
            out.append(child)
    while len(out) < n:                      # fall back to the seed if stuck
        out.append(SEED_SMILES)
    return out


def run_ga(run_id, budget, alphabet, pop_size=10):
    """Mutation and crossover GA, elitist selection, fixed oracle budget."""
    rng = random.Random(run_id)
    history, parents, used = [], [SEED_SMILES], 0
    while used < budget:
        n = min(pop_size, budget - used)
        cand = propose(parents, n, rng, alphabet)
        scores = dock_batch(cand)
        used += n
        for s, sc in zip(cand, scores):
            history.append({"smiles": s, "score": sc, "evaluation": len(history) + 1})
        scored = [(sc, s) for s, sc in zip(cand, scores) if sc is not None]
        pool = scored + [(h["score"], h["smiles"]) for h in history
                         if h["score"] is not None]
        pool.sort(key=lambda x: x[0])
        parents = [s for _, s in pool[:5]] or [SEED_SMILES]
    return history


def run_random(run_id, budget, alphabet):
    """Random mutations of the seed, no selection pressure."""
    rng = random.Random(1000 + run_id)
    cand = propose([SEED_SMILES], budget, rng, alphabet)
    scores = dock_batch(cand)
    return [{"smiles": s, "score": sc, "evaluation": i + 1}
            for i, (s, sc) in enumerate(zip(cand, scores))]


def drug_like_alphabet():
    """Restrict the SELFIES alphabet to elements common in drug-like molecules.

    The full robust alphabet contains exotic and charged species that would make
    the baseline weaker than necessary, so we keep only the organic subset plus
    the ring and branch tokens.
    """
    keep = {"C", "N", "O", "F", "Cl", "Br", "S", "Ring", "Branch"}
    return [t for t in sorted(sf.get_semantic_robust_alphabet())
            if any(k in t for k in keep) and "+" not in t and "-" not in t]


def redock_dziner():
    """Re-score every dZiner WDR5 proposal on this oracle instance.

    The scores recorded in the paper came from a different AutoDock Vina build,
    so they cannot be compared against the baselines directly.
    """
    import csv

    root = Path(__file__).parent / "results" / "1.binding-WDR5" / "new_candidate"
    rows = []
    for model in ("gpt-4o", "anthropic"):
        for path in sorted((root / model).glob("WDR5-20-it(*).csv")):
            with open(path) as fh:
                for r in csv.DictReader(fh):
                    if r["Validity"] == "Valid":
                        rows.append({"model": model, "run": path.stem,
                                     "iteration": int(r["Iteration"]),
                                     "smiles": r["SMILES"],
                                     "paper_score": float(r["Docking Score"])})

    uniq = sorted({r["smiles"] for r in rows})
    print(f"re-docking {len(uniq)} unique dZiner molecules", flush=True)
    scores = dict(zip(uniq, dock_batch(uniq)))
    for r in rows:
        r["score"] = scores[r["smiles"]]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dziner_redocked.json").write_text(json.dumps(rows, indent=1))
    print(f"wrote {OUT / 'dziner_redocked.json'}")


def best_so_far(scores, budget):
    """Running minimum over a run, padded to the full budget."""
    out, best = [], None
    for s in scores[:budget]:
        if s is not None and (best is None or s < best):
            best = s
        out.append(best)
    return out + [out[-1]] * (budget - len(out)) if out else []


def analyze(budget=20):
    """Build the best-so-far comparison figure and print the summary table."""
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans",
        "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    })

    curves = {}
    for method in ("ga", "random"):
        runs = [json.loads(p.read_text())["history"]
                for p in sorted(OUT.glob(f"{method}_run*.json"))]
        curves[method] = [best_so_far([h["score"] for h in r], budget) for r in runs]

    redocked = json.loads((OUT / "dziner_redocked.json").read_text())
    for model, label in (("gpt-4o", "dziner_gpt4o"), ("anthropic", "dziner_claude")):
        runs = {}
        for r in redocked:
            if r["model"] == model:
                runs.setdefault(r["run"], []).append((r["iteration"], r["score"]))
        curves[label] = [best_so_far([s for _, s in sorted(v)], budget)
                         for v in runs.values()]

    style = {
        "dziner_claude": ("dZiner (Claude 3.5 Sonnet)", "#1f77b4", "-"),
        "dziner_gpt4o": ("dZiner (GPT-4o)", "#d62728", "-"),
        "ga": ("Genetic algorithm", "#2ca02c", "--"),
        "random": ("Random mutation", "#7f7f7f", ":"),
    }

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    x = np.arange(1, budget + 1)
    print(f"\n{'method':28s} {'mean best':>10s} {'std':>6s} {'per-run best'}")
    for key, (label, color, ls) in style.items():
        arr = np.array([c for c in curves[key] if c], dtype=float)
        mean, sem = arr.mean(0), arr.std(0) / np.sqrt(len(arr))
        ax.plot(x, mean, ls, color=color, label=label, lw=1.8)
        ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.15, lw=0)
        finals = arr[:, -1]
        print(f"{label:28s} {finals.mean():10.2f} {finals.std():6.2f} "
              f"{[round(v, 1) for v in finals]}")

    ax.axhline(SEED_SCORE, color="k", lw=0.9, ls="-.", alpha=0.6)
    ax.annotate("seed candidate", (3.2, SEED_SCORE), textcoords="offset points",
                xytext=(4, 7), ha="left", fontsize=8, color="k", alpha=0.7)
    ax.set_xlabel("Oracle calls (AutoDock Vina evaluations)")
    ax.set_ylabel("Best docking score so far (kcal/mol)")
    ax.set_xlim(1, budget)
    ax.legend(loc="upper right", frameon=False, ncol=1)
    fig.tight_layout()

    dest = Path(__file__).parents[1] / "docs" / "source" / "_static"
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / "baseline_comparison.png", bbox_inches="tight")
    print(f"\nwrote {dest / 'baseline_comparison.png'}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "redock":
        return redock_dziner()
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        return analyze()
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    alphabet = drug_like_alphabet()
    OUT.mkdir(parents=True, exist_ok=True)

    for name, fn in (("ga", run_ga), ("random", run_random)):
        for run_id in range(1, n_runs + 1):
            path = OUT / f"{name}_run{run_id}.json"
            if path.exists():
                continue
            history = (fn(run_id, budget, alphabet) if name == "ga"
                       else fn(run_id, budget, alphabet))
            best = min((h["score"] for h in history if h["score"] is not None),
                       default=None)
            path.write_text(json.dumps(
                {"method": name, "run": run_id, "budget": budget,
                 "seed_smiles": SEED_SMILES, "best": best, "history": history},
                indent=1))
            print(f"{name} run {run_id}: best {best}", flush=True)


if __name__ == "__main__":
    main()
