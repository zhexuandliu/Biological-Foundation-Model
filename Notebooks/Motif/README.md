# Motif: does a DNA language model know whether a motif works in its context?

Experiments shown at the 2026-10-27 group meeting, plus the notebooks that produce their inputs.

**Question.** A transcription-factor motif in DNA is sometimes bound and sometimes not. Do the hidden states
of a DNA language model at the motif's position carry that information? We fit a linear direction (the
**function CAV**) that separates ChIP-seq-bound from unbound copies of the same motif, matched on motif
strength, GC content and CpG. The direction gives each motif occurrence a probability, written P(bound).

## How to run

Every notebook runs in Colab and is self-contained: it installs its own packages and mounts Google Drive.
Data and results live on Drive, not in this repo, under

```
MyDrive/GitHub/Biological-Foundation-Model/Notebooks/EP Pair Evaluation/per_occurrence/motif_token_study/
```

## Experiments from the 2026-10-27 meeting

Run in this order; later notebooks read what earlier ones wrote to Drive.

| notebook | what it asks | status / result |
|---|---|---|
| `Partner Insertion - Does a Co-operating Motif Raise P(bound).ipynb` | Insert a known partner motif 6–150 bp from a motif. Does P(bound) rise more than when a random word of the same length is inserted? NT-v2 500M. | Run. 9 pairs: 5 up, 2 no change, 2 down. Strongest: SP2 + NFYA. |
| `Partner Insertion - Cross-Model.ipynb` | The same 34,290 sequences, on HyenaDNA, DNABERT-2, GENA-LM and NT 2.5B. | Run. Same pattern in every model (between-model Spearman 0.78–1.00); NT 2.5B is the clearest. |
| `19 - Partner Deletion - Erasing a Natural Co-operating Motif Lowers the Function CAV Readout.ipynb` | Reverse of Partner Insertion, on natural windows: for the same focal/partner pairs and frozen CAVs, windows (bound and unbound) that already carry the partner within 150 bp; the partner's bases are replaced by random bases, against a sham edit of the same length at the mirror position; effect = ΔP(erase) − ΔP(sham) per window, Wilcoxon; layer 0 must not move; by distance and layer; co-occurrence of the partner in bound vs unbound windows; example windows. Section 1 CPU, 2 GPU, 3 CPU. Writes `partner_delete/`. | Run 2026-12-07 (NT-v2 500M, L15). In bound windows, erasing the partner lowers P(bound) for 5 of 9 pairs, p < 1e-4: SP2 + NFYA −0.044 (88% of windows go down; −0.08 within 25 bp), SP4 −0.025, SP1 −0.022, ELF1 −0.012, STAT1 −0.008 (only within 25 bp). GABPA and ETV1: no effect. FOXA1/FOXA3 + JUND go up. This mirrors Partner Insertion pair by pair (Spearman ≈ 0.86). NFYA lies within 150 bp in 37% of bound SP2 windows vs 4% of unbound ones. |
| `Function CAV - Cross-Model, Region 8.ipynb` | Fit the function direction on HyenaDNA, DNABERT-2 and GENA-LM. Does adding it to motifbreakR still improve MPRA prediction in region 8 (LDLR promoter)? | Run in Colab (this copy has no outputs). The direction exists in every model (AUC 0.74–0.78), but the MPRA gain appears only for NT-v2 500M. |
| `Function CAV - NT 2.5B, Region 8.ipynb` | Same, NT 2.5B. | Run. Highest AUC (0.80), no MPRA gain. |
| `Function CAV - Cross-Model, Region 0.ipynb` | Same as region 8, for region 0 (SORT1 enhancer). | Run. |
| `Function CAV - NT 2.5B, Region 0.ipynb` | NT 2.5B on region 0. | Run. AUC 0.79 (> NT-v2 500M 0.77), but motifbreakR + CAV Pearson 0.25 vs 0.40 for NT-v2 500M. |
| `Function CAV - NT v2 100M and 250M, Region 0.ipynb` | Model size within one family: NT-v2 100M / 250M / 500M. | **Not run yet.** |

### Follow-ups from the meeting

| notebook | what it asks | status |
|---|---|---|
| `MPRA Evaluation - Tolerant Metric and CAV Confidence.ipynb` | (A) Score motifbreakR vs motifbreakR + CAV with smoothed tracks and with hits/misses allowing ±k bp offset; (B) does the CAV's own confidence (P(bound), held-out AUC) tell where it beats motifbreakR? (C) per-occurrence calibration. CPU only, reads existing fits. | Run 2026-11-05. |
| `Pooled Regions 1 - Sites and Fits for Every MPRA Region.ipynb` | Hits, sites and function-CAV fits for all 21 MPRA regions, five models, one fit per TF shared by all regions, each model at the layer it used before. Section 1 CPU, Section 2 GPU (resumable). Writes `fcav_pool/`. | Built 2026-11-07, **not run yet**. |
| `Pooled Regions 1d - Sites from the Middle Backward (third CPU session).ipynb`, `Pooled Regions 1e - Sites from the Middle Forward (fourth CPU session).ipynb` | Two more CPU copies of 1.1–1.4: the TFs still unbuilt are split at the middle; 1d builds toward the start, 1e toward the end. Run 1.5 (main notebook) after all four sessions print `done`. | Built 2026-11-07. |
| `Pooled Regions 1c-<model> - Fits, <model> only (GPU session).ipynb` (five: nt500m, dnabert2, genalm, hyenadna, nt2p5b) | 1c with one model each, for five GPU sessions in parallel. | Built 2026-11-07. |
| `Pooled Regions 2 - MPRA Evaluation over Every Region.ipynb` | motifbreakR vs motifbreakR + CAV on every region; pooled over all / HepG2-K562 / other-cell regions with two nulls; gain vs number of peaks and vs the CAV's confidence; per-occurrence calibration over all regions. CPU only. | Built 2026-11-07, **not run yet**. |
| `Malinois MPRA - Allelic Effects vs Function CAV.ipynb` | Gosai et al. 2024 Supp. Table 2: ~330k SNVs (UKBB/GTEx), both alleles measured in HepG2, K562 and SK-N-SH. Is the allelic effect larger where the CAV says the motif is bound; does motifbreakR + CAV beat motifbreakR; is it stronger in HepG2/K562 than in SK-N-SH? NT-v2 500M directions of the pooled run, no refit. Section 1 CPU, 2 GPU, 3 any. | Built 2026-11-09, **not run yet**. |
| `Malinois MPRA 2 - Only TFs with a Good CAV (AUC Thresholds).ipynb` | The Malinois analyses (calibration, direction, within-TF interaction, T1 prediction, detection, cell contrast) repeated on TFs with held-out ChIP AUC ≥ 0.70 / 0.75 / 0.80 (thresholds fixed in advance). CPU, reads `malinois/`. | Built 2026-11-09, **not run yet**. |
| `Malinois MPRA 3 - deltaSVM Baseline and P(bound) on Top.ipynb` | A real sequence-only, non-deep-learning baseline: deltaSVM (gkm-SVM trained on ENCODE DNase peaks, one model per cell: HepG2, K562, SK-N-SH). How well it predicts the Malinois allelic effects vs motifbreakR, and whether P(bound) adds to it (CV Pearson gain, within-TF deltaSVM × P, detection AUROC, cell contrast), per CAV-AUC tier. Section 1 CPU, once per cell (three sessions can run at once, ~1–3 h each); Section 2 CPU. | Built 2026-11-15, **not run yet**. |
| `motifbreakR Diagnosis - Why It Fails, Malinois and Kircher.ipynb` | Why motifbreakR predicts MPRA effects poorly: how much of Δ is predictable (noise ceiling), whether clear effects fall where motifbreakR calls, element activity, |alleleDiff| vs effect, per-TF correlations (by ChIP source cell), the pick among several motifs; the same checks on the 21 Kircher regions, and the two datasets side by side. CPU, reads `malinois/` and `fcav_pool/`. | Built 2026-11-15, **not run yet**. |
| `Malinois MPRA 4 - Summed motifbreakR, Each Call Weighted by P(bound).ipynb` | Every motifbreakR call kept and weighted by its occurrence's P(bound), then summed per variant (main rule Σ alleleDiff × P, fixed in advance; plus within-TF percentile variants and a learned 2-weight mix), against summed motifbreakR on the same calls. Pearson / Spearman / AUROC gains with N2 nulls, bootstrap CI, HepG2/K562 − SK-N-SH contrast, per CAV-AUC tier. CPU. | Built 2026-11-15, **not run yet**. |
| `Malinois MPRA 5 - ΔP, the CAV's Own Prediction of the Mutation Effect.ipynb` | Every (variant, motif occurrence) window re-embedded with the alternative base; ΔP = P(bound | alt) − P(bound | ref) with the same NT-v2 500M L24 directions. ΣΔP over all of a variant's occurrences vs motifbreakR / summed motifbreakR / deltaSVM (incl. variants motifbreakR does not call), its CV gain on top of them per CAV-AUC tier with N2, and the HepG2/K562 − SK-N-SH contrast. Section 1 GPU (~45–60 min), Section 2 CPU. | Built 2026-11-15, **not run yet**. |
| `Malinois MPRA 6 - More TFs, Every JASPAR Motif with HepG2 or K562 ChIP.ipynb` | The 251 TFs were only those with a Kircher-region hit. Builds sites (same procedure as Pooled Regions 1) and NT-v2 500M L24 fits for every other JASPAR motif with HepG2/K562 ChIP-seq, then Malinois hits / motifbreakR calls / leakage, P(bound | ref) and P(bound | alt), and compares ΣΔP vs summed motifbreakR for the 251 TFs, the new TFs and all TFs, per AUC tier. Writes `fcav_more/` and `malinois/more/` only. Section 1 CPU (multi-session), 2 CPU, 3 GPU, 4 CPU. | Built 2026-11-15, **not run yet**. |
| `Kircher ΔP - the CAV's Own Prediction on the Saturation-Mutagenesis Regions.ipynb` | Malinois 5 on the 21 Kircher regions: every (SNV, occurrence) window re-embedded with the alternative base; ΣΔP per SNV vs motifbreakR and summed motifbreakR, per region and HepG2/K562 vs other regions, TF-shuffle null, summed motifbreakR + ΣΔP leave-one-region-out; tiers all / AUC ≥ 0.75. GPU, ~5–10 min. | Built 2026-11-15, **not run yet**. |
| `ΔP Gate on motifbreakR - Malinois and Kircher.ipynb` | ΔP as a continuous gate on motifbreakR, nothing fitted: each call's alleleDiff × within-TF percentile of its TF's |ΔP| (main), 0.5 + percentile, direction agreement, and the old P(bound | ref) gate for reference; per variant the largest |gated score|, vs motifbreakR on the same variants; N2; Malinois per AUC tier and Kircher per region. CPU, reads the saved ΔP. | Built 2026-11-15, **not run yet**. |
| `ΔP Gate 2 - Why It Works, and Robustness.ipynb` | Ablation of the gate (raw P vs within-TF percentile; motifbreakR's call then weight vs weight then pick; choice only) on Malinois and Kircher; leave-one-TF-out on Malinois (AUC ≥ 0.75 / 0.80) and leave-one-region-out / without regions 0 and 8 on Kircher. CPU, ~5–15 min. | Built 2026-11-16, **not run yet**. |
| `P Gate with Five Models - Malinois and Kircher.ipynb` | The P(bound | ref) percentile gate on motifbreakR with the function CAVs of all five pooled-run models (NT-v2 500M L24, DNABERT-2 L4, GENA-LM L11, HyenaDNA L3, NT 2.5B L14). Section 1 GPU (one session per model): Malinois P(bound) → `malinois/p_<model>/`; Section 2 CPU: Kircher for all five (P stored in the fits) and Malinois for the models done; N2, tiers by each model's AUC. | Built 2026-11-16, **not run yet**. |
| `Highlight Cases - Where the CAV Gate Changes motifbreakR.ipynb` | Concrete variants where the NT-v2 500M P gate changes motifbreakR's prediction: counts of sign fixed vs broken and false alarm removed vs real effect suppressed (so the examples are not cherry-picked), top cases with nearest gene (Ensembl REST), per-case element figures (Malinois) and mirrored region tracks (the 4 HepG2/K562 Kircher regions). CPU. | Built 2026-11-16, **not run yet**. |
| `14 - Few-Shot Learning Curve - Function CAV vs Supervised Sequence Models.ipynb` | Low-label advantage of the language model: with N = 5–500 bound/unbound pairs per TF (fixed 200-pair test set, nested draws, 5 repeats), the mean-difference CAV (fixed / CV-chosen layer, plus LDA and logistic) vs k-mer logistic, gkm-SVM and a one-hot CNN trained from scratch on the same pairs; paired difference and crossover N; model-size series NT-v2 50M/100M/250M/500M and NT 2.5B. Section 0 any, 1 GPU, 2 CPU (parallel), 3 GPU, 4 any. Writes `fewshot/`. | Built 2026-12-06, **not run yet**. |
| `14b - Few-Shot Learning Curve - Results So Far.ipynb` | Reads whatever 14 has written to `fewshot/` and prints the learning curves (median AUC over TFs with bootstrap CI, on the TFs every arm finished), CAV vs each baseline paired over TFs, the NT size series (50M-2.5B) and the CV-chosen layers. Any runtime. Writes `fewshot/summary_*.csv/png`. | Built 2026-12-07. |
| `15 - Layer 2 Baselines - Function CAV vs gkm-SVM, One-Hot, k-mer and CNN, Chromosome Folds.ipynb` | Layer 2 (occupancy): on the matched ENCODE sites of every TF (`fcav_pool/sites/`, bound vs unbound copies of the same motif, matched on PWM, GC, CpG), the mean-difference function CAV (every layer; logistic at the fixed layer) vs PWM, PWM + GC + CpG, one-hot logistic (± 10 / ± 50 bp), k-mer logistic, gkm-SVM and a one-hot CNN trained on the same sites; one chromosome → fold map (5 folds) for every TF and method; rank-average test of whether the CAV adds to the best baseline. Section 0 any, 1 GPU, 2 CPU (several sessions, `PART`), 3 GPU, 4 any. Writes `layer2/`. | Built 2026-12-06, **not run yet**. Local test without gkm-SVM on 13 TFs: k-mer up to 0.89 (SP2), one-hot ± 10 bp up to 0.85 (DMTF1), PWM 0.50–0.63. |
| `16 - Layer 1 PBM - PWM Scan vs Presence CAV, Human PBMs.ipynb` | Layer 1 (motif recognition): given a PBM probe and a TF, is the probe bright (> mean + 4 SD)? Human CIS-BP 3.10 PBMs (direct PBM motifs; Barrera mutants and 5mC arrays dropped; QC ≥ 50 bright probes and p99.9/median ≥ 3), 147 experiments / 72 TFs with a JASPAR CORE single-TF matrix. PWM scan (best log-odds, sum occupancy, both strands) vs a presence CAV refitted per TF on synthetic probe-length pairs (site drawn from the same JASPAR matrix vs the site randomised; all-token mean readout; max over strands); layer chosen on synthetic data. No PBM labels used by either method; PBM-derived JASPAR matrices reported apart. Section 0 CPU (downloads by byte range), 1 CPU, 2 GPU, 3 any. Writes `pbm/`. | Built 2026-12-06, **not run yet**. Local PWM check: median AUROC 0.88 (61 TFs, non-PBM matrices). |
| `17 - Layer 2 Occupancy - PWM vs Occupancy CAV on Motif Occurrences in Open Chromatin, HepG2 and K562.ipynb` | Layer 2 as in Jingyuan's outline: natural (unmatched) FIMO occurrences of each TF's motif in the DNase peaks of HepG2 / K562 (random sample, `N_OCC` = 2000 per cell), labelled bound if the motif centre lies in a reproducible (IDR) ChIP peak of that TF in that cell. PWM log-odds and FIMO p vs the mean-difference occupancy CAV (fcav_pool sites), refitted per chromosome fold so no scored occurrence shares a chromosome with the CAV's training sites; rank-average PWM + CAV; depth curve; near-miss sensitivity. Section 0 CPU (`PART`), 1 GPU, 2 any. Writes `layer2_occ/`. | Run 2026-12-07: 339 (TF, cell) units; median AUROC CAV 0.580 vs PWM 0.564 (CAV wins 204/339, p = 2e-7), PWM + CAV 0.597 (wins 274/339); depth curve peaks at L10-12. |
| `18 - Layer 2 Occupancy - Unmatched CAV Trained on Occurrences vs PWM, GC and CpG Baselines, Layer by Inner CV.ipynb` | Follow-up to 17 on the same occurrences and labels: CAVs trained without matching, directly on the occurrences (mean difference pooled over cells or per cell, L2 logistic per cell), next to the matched CAV of 17; logistic baselines on GC/CpG and PWM + GC/CpG; every model refitted per chromosome fold; layer chosen per outer fold by an inner CV on the training folds; rank-average baseline + CAV. Section 1 GPU, 2 any. Writes `layer2_unm/`. | Built 2026-12-07, **not run yet**. |
| `18b - Layer 2 Occupancy - Section 1 of 18 in Reverse TF Order, Second GPU Session.ipynb` | Section 1 of 18 with `ORDER = "reverse"`, run in a second GPU session at the same time as 18 to halve the time; the two sessions skip TFs the other has finished or claimed (`.claim` files). | Built 2026-12-07, **not run yet**. |

Takeaway from the meeting: the partner-insertion experiment is well controlled and its result is consistent
across models. The MPRA comparison is noisy, because each region has only one to three strong peaks, so a
single wrong motif choice decides the correlation.

## `upstream/`: where the inputs come from

These are the NT-v2 500M notebooks that produce the motif sites, the MPRA windows and the reference
function directions that every notebook above reads. They are the source of the results in the 2026-10-20
write-up. The copies here are the code, without outputs.

| notebook | writes (on Drive) |
|---|---|
| `Function CAV - Strict Labels, PWM-GC-CpG-Matched Ridge, Region 8.ipynb` | Section 1 only is used: region 8 SNVs, JASPAR hits, ChIP-matched sites → `fcav_pgc_hk/` |
| `Function CAV - Strict Labels, PWM-GC-CpG-Matched L2 Logistic, Region 8.ipynb` | NT-v2 500M function directions, region 8 → `fcav_pgc_hk_lr/` |
| `Function CAV - Strict Labels, PWM-GC-CpG-Matched L2 Logistic, Region 0.ipynb` | sites + directions, region 0 → `fcav_pgc_hk_r0/`, `fcav_pgc_hk_lr_r0/` |
| `Function CAV - Strict Labels, PWM-GC-CpG-Matched L2 Logistic, Region 20.ipynb` | sites + directions, region 20 → `fcav_pgc_hk_r20/`, `fcav_pgc_hk_lr_r20/` |
| `Hit Selection - Function CAV vs PWM, Regions 0 8 20.ipynb` | motifbreakR vs motifbreakR + CAV on the three HepG2 MPRA regions (with outputs) |

## Data

- MPRA: saturation mutagenesis of regulatory elements (Kircher et al. 2019, CAGI5). Region 0 = SORT1
  enhancer, region 8 = LDLR promoter, region 20 = F9 promoter (all HepG2).
- ChIP-seq and DNase: ENCODE, HepG2 and K562.
- Motifs: JASPAR vertebrate matrices, scanned with FIMO.
