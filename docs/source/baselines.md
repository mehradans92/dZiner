# Comparison Against Conventional Optimizers

dZiner is designed for problems where each property evaluation is expensive, so the
relevant question is not what an optimizer reaches in the limit but what it reaches
in a few tens of calls. In
[this analysis](https://github.com/mehradans92/dziner/blob/main/paper/baseline_optimizers.py)
we compare dZiner against a genetic algorithm and a random-mutation control on the
WDR5 ligand task, all capped at 20 oracle calls.

## How the baselines work

Both baselines operate on SELFIES rather than SMILES. The seed molecule encodes to a
string of 45 SELFIES tokens, beginning `[C][N][C][C][N][Branch2]...`, and because
the SELFIES grammar is self-correcting, any sequence of tokens decodes to a
chemically valid molecule. This matters at a small budget: random single-character
edits to the seed's SMILES string yield a valid molecule only 28% of the time,
against 100% for single-token edits to its SELFIES, so a SMILES operator would burn
most of its 20 calls on broken strings rather than on chemistry.

A **mutation** picks one of the 45 positions at random and does one of three things:
replaces the token with another drawn from a 29-token alphabet, inserts a new token
at that position, or deletes the token. The alphabet is the semantically robust
SELFIES alphabet restricted to C, N, O, F, Cl, Br, S and the ring and branch tokens.
Charged tokens are excluded because inserting them next to the seed's nitro group
produces radicals that Vina refuses to dock. Single-token edits translate into
recognisable chemical moves. Three examples drawn from the seed:

```
O=C(Nc1cc([N+](=O)[O-])ccc1N1CCCNC1)c1ccccc1Cl   piperazine expanded to a diazepane
C=[N+]([O-])c1ccc(N2CCN(C)CC2)c(NC(=O)c2ccccc2Cl)c1   nitro group relocated
O=C(NCC1=CNCC=N1)c1ccccc1Cl                      aromatic core replaced
```

This mutation operator follows the SELFIES-based genetic algorithm of
[Nigam et al.](https://arxiv.org/abs/1909.11655), which likewise relies on the
robustness of SELFIES to avoid expert-defined mutation rules. A **crossover**, which
that work does not use, cuts the token sequences of two parents at random points and
joins the prefix of one to the suffix of the other.

The **genetic algorithm** runs these operators in generations of 10. Each generation
proposes 10 molecules, using crossover 30% of the time once more than one parent
exists and mutation otherwise, docks all 10, then takes the 5 best-scoring molecules
seen so far as the parents of the next generation. A 20-call budget therefore buys
the initial population and one round of selection.

The **random-mutation control** applies the same mutation operator to the seed 20
times independently, with no crossover and no selection. Comparing it against the GA
separates what the operator contributes from what evolution contributes.

Evolutionary methods are not inherently knowledge-free, but the knowledge has to be
compiled in beforehand. It enters as curated operators, as in
[R²GB-GA](https://doi.org/10.1021/jacsau.6c00094), which restricts mutation to 362
medicinal-chemistry reaction templates so edits land on synthetically reasonable
sites; as constraints inside the crossover, as in
[GB-GA](https://pubs.rsc.org/sc/article/10/12/3567/622712/A-graph-based-genetic-algorithm-and-generative),
which discards macrocycles, allene centres in rings and bad valences; or as filters
and fitness terms. In each case a chemist encodes the rule as SMARTS or as code
before the run, and acting on a new piece of literature means editing the
implementation. The operators used here are deliberately generic, so this comparison
measures a knowledge-free GA; a template-driven GA would be a stronger baseline on
synthetic accessibility, though its templates are still fixed for the duration of a
run. dZiner differs in when the knowledge arrives: guidelines are retrieved from the
literature during the run and constraints are given as natural-language text, so
changing the design brief changes no code.

## Protocol

Every method starts from WDR5-0102,
`CN1CCN(C2=C(NC(C3=CC=CC=C3Cl)=O)C=C([N+]([O-])=O)C=C2)CC1`, and is scored by
AutoDock Vina through `dockstring` against the WDR5 receptor in this repository.
Each gets 20 oracle calls per run over 5 independent runs.

The dZiner curves come from the WDR5 runs reported in the paper, re-scored here.
`dockstring` builds the ligand conformer with RDKit before Vina runs, so a different
RDKit version gives a different starting pose and a slightly different score; the
seed is -6.7 in the paper and -6.9 on the current stack. Re-scoring puts every
number on this page on one software stack. Vina itself is seeded, so repeat calls on
a fixed stack are deterministic.

Candidates are screened with RDKit before docking, requiring a successful parse, no
radical electrons and a successful ETKDG embedding. This criterion agrees with
dZiner's own validity label on all 192 of its WDR5 proposals, 17 invalid and 175
valid, with no disagreements. The screen means the baselines spend all 20 calls on
molecules the oracle will score, whereas dZiner only learns a proposal is bad once
the tool rejects it and averaged 18.5 successful calls out of 20. The budget
accounting therefore favours the baselines.

## Results

```{image} _static/baseline_comparison.png
:alt: Best docking score so far against number of oracle calls
:width: 100%
```

Best docking score reached so far against oracle calls, in kcal/mol, lower is
better. Shaded bands are the standard error over 5 runs.

| Method | Best per run (kcal/mol) | Mean | Gain over seed |
|---|---|---|---|
| dZiner (Claude 3.5 Sonnet) | -8.8, -9.7, -8.3, -7.7, -8.6 | **-8.62** | 1.72 |
| dZiner (GPT-4o) | -8.1, -8.5, -9.0, -8.0, -9.3 | **-8.58** | 1.68 |
| Random mutation | -7.4, -7.5, -8.2, -8.2, -8.0 | -7.86 | 0.96 |
| Genetic algorithm | -7.6, -8.2, -7.3, -7.8, -7.2 | -7.62 | 0.72 |

Both dZiner configurations improve on the seed by about 1.7 kcal/mol, roughly twice
the gain of either baseline, and the separation is larger than the spread across
runs. The curves show where that comes from: dZiner matches the score the GA reaches
after its full 20 calls within 2 to 3 calls, and the score random mutation reaches
after 20 calls within 3 calls, then keeps improving. The baselines spend their budget
recovering ground dZiner covers in its first few proposals.

The GA does not separate from the random control, and here ends marginally behind
it. With 20 calls it has evaluated its initial population and selected once, so the
outcome is dominated by the mutation operator rather than by selection. That is the
expected behaviour of an evolutionary method at this budget, and it is the reason
the control is included.

## Knowledge or iteration?

A separate question is whether dZiner's advantage comes from the retrieved knowledge
or simply from running any iterative loop over an oracle. A
[separate ablation](https://github.com/mehradans92/dziner/blob/main/paper/4.exploration-vs-exploitation.ipynb)
answers this by running the same agent on the same task with literature retrieval
switched off. It reaches -7.80 with GPT-4o and -7.98 with Claude 3.5 Sonnet, against
-8.78 for both models with retrieval on. Those four numbers were produced on a
single software stack, so they are directly comparable to each other.

The knowledge-free agent therefore lands in the same -7.6 to -8.0 band as the
genetic algorithm and random mutation, despite having the full agentic loop, the
same budget and the same oracle. The iterative workflow alone buys roughly what a
conventional optimizer buys. The separation only appears once design guidelines are
retrieved from the literature.

These runs characterise the low-budget regime only. A genetic algorithm given
thousands of calls will likely find stronger binders than anything here. Docking
score is also a proxy; a lower Vina score does not establish higher measured
affinity.
