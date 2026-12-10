# VietRevAudit: A Multimodal Benchmark for Revenue Audit Anomaly Detection under Vietnamese Accounting Practice

*Bản nháp Markdown, đã được thay bằng `ieee/paper.tex` (có trích dẫn đã kiểm chứng). Draft v0.1. Author names omitted. Numbers are from `docs/paper/results/`, reproducible from the seeds listed there.*

## Abstract

Detecting misstated revenue is a core task in financial audit, yet public benchmarks for it are scarce: existing sets are bank-transaction fraud (PaySim), foreign ERP journals, or receipt images without a ledger. None follows Vietnamese practice, where each sale produces a structured e-invoice, delivery paperwork and a ledger posting under Circular 200, with VAT at 8%, 10% or 5%. We present **VietRevAudit**, a synthetic benchmark of six companies in five industries over two years (36 k invoices at scale S, 366 k at scale M). The generator is calibrated to noise-perturbed aggregate statistics of one real fuel distributor's 2025 sales register; no real record is released. We inject **12 misstatement types** mapped to audit assertions, each at three difficulty levels, together with six kinds of valid-but-suspicious *hard negatives*. Each error is labelled with the *evidence modality* needed to see it (ledger, e-invoice, delivery documents, post-period data, master data, image), which lets us measure what each source of evidence adds. Three splits test generalization across time and across unseen companies. On the detection task, an ablation over evidence modalities shows that a gradient-boosted model's recall at a 3% review budget rises from 0.17 (ledger only) to 0.88 (all modalities) at scale M, and that a hand-written rule set reaches 0.87 but is optimistic by construction. Document tampering is invisible to every tabular method (recall below 0.02); comparing OCR output with the e-invoice catches altered amounts and dates (recall 1.00) but not a one-letter change in a buyer name (0.00), on documents rendered by the same layouts the extractor was built for. We report fidelity to the real statistics honestly: a linear discriminator cannot separate synthetic from real records (AUC 0.50), but a gradient-boosted one still can (AUC 0.84).

## 1 Introduction

Auditors test revenue by sampling transactions and tracing each to supporting evidence. Machine-learning support for this is hard to study for two reasons. Real ledgers are confidential, and the available public data answer different questions. PaySim and credit-card sets contain transactions with no accounting structure; synthetic ERP journal sets (e.g. those used for deep autoencoder anomaly detection) carry no source documents; document-understanding sets (receipts, invoices) carry no ledger. Revenue misstatement, however, is defined by *disagreement between sources*: an invoice dated in December whose delivery note is dated January is wrong only because two documents disagree.

We contribute:
1. **A multi-source dataset** (e-invoice header and lines, delivery and return notes, ledger, payments, customer master) for six synthetic companies, with **12 error types x 3 levels** and hard negatives (Section 3).
2. **A calibration and privacy procedure** that uses only perturbed aggregates of real data, and a **fidelity audit** against the real register including negative results (Section 4).
3. **Tasks and baselines**: document field extraction and tamper detection (T1), error detection with an evidence-modality ablation (T3), and a chronological/company split protocol (Section 5).
4. Findings about what matters: evidence modality dominates model choice, and generalization to unseen companies depends strongly on scale.

## 2 Related work

*Financial anomaly datasets.* PaySim simulates mobile-money transactions; Schreyer et al. study journal-entry anomalies in ERP data with autoencoders; both lack documents and Vietnamese structure. *Document understanding.* CORD, SROIE, DocILE and Vietnamese receipt sets (MC-OCR) provide field annotations but no ledger to reconcile against. *Synthetic data fidelity.* Evaluating tabular generators by classifier two-sample tests (C2ST), distance to closest record (DCR) and marginal divergences is standard in the synthetic-data literature; we adopt all three. *(To be completed with citations in the camera-ready pass; see Limitations for what we did not verify.)*

## 3 The dataset

**Companies and tables.** C01 (fuel distribution, calibrated), C02 (distribution), C03 (manufacturing), C04 (construction) are in-distribution; C05 (distribution, new company) and C06 (pharmacy, new industry) are held out. Tables: `invoices` (header, series, number, buyer, tax code, amounts), `lines` (product, quantity, price, VAT rate and amount), `deliveries` (outbound and return notes with confirmation dates), `ledger` (accounts 511, 521, 711, 3331 against 131 or 111), `payments`, `customers` (with tax code, creation date, related-party flag). Retail invoices follow the real register (no delivery note, cash). Natural credit notes (about 14% in the calibrated company) are valid and make negative amounts common.

**Error taxonomy.** Table 1 lists the 12 types, with the assertion tested and the evidence needed.

| Code | Misstatement | Assertion | Evidence |
|---|---|---|---|
| CUT-01 | Revenue recorded before delivery (delivery in next period) | Cut-off | e-invoice + delivery |
| CUT-02 | Year-end fictitious sale reversed after year-end | Cut-off; Occurrence | e-invoice + ledger + post-period |
| EXI-01 | Invoice without actual delivery | Occurrence | e-invoice + delivery |
| EXI-02 | Fictitious customer | Occurrence | master + payments |
| DUP-01 | Duplicate recognition | Occurrence | e-invoice + ledger |
| ACC-01 | Ledger amount differs from invoice | Accuracy | e-invoice + ledger |
| ACC-02 | Wrong quantity or unit price on a line | Accuracy | e-invoice |
| ACC-03 | Wrong VAT rate or amount | Accuracy | e-invoice |
| CLS-01 | Wrong revenue account (e.g. asset disposal in 511) | Classification | e-invoice + ledger |
| REL-01 | Related-party sale at abnormal price | Presentation; Accuracy | e-invoice + master |
| DOC-01 | Document altered after issue | Occurrence; Accuracy | image + e-invoice |
| ROT-01 | Period-end stuffing then returns | Cut-off; Occurrence | e-invoice + delivery + post-period |

Levels: **L1** is visible with a single comparison; **L2** is partially masked (small deviation, adjacent dates, missing references); **L3** is disguised (e.g. a split credit note, a partial payment to look legitimate, a one-letter change in a buyer name). Hard negatives (year-end sale properly delivered, small price adjustment, asset disposal correctly in 711, related-party sale at fair price, large new customer that pays, repeat order with identical lines) look like errors but are correct.

**Splits.** `train`/`val` are 2024 invoices of C01 to C04. `test_temporal` is 2025 for the same companies. `test_company` is C05 and C06 in both years. Invoice numbers are renumbered by date within a series and all identifiers are shuffled, so generation order carries no label information.

**Scale.**

| Scale | Invoices | Lines | Ledger rows | Errors |
|---|---|---|---|---|
| S | 36,515 | 55,849 | 73,110 | 773 |
| M | 366,021 | 558,454 | 732,978 | 9,066 |

## 4 Calibration, privacy and fidelity

**Calibration.** From the real 2025 register (5,367 invoice lines, about 200 named customers) we extract: histograms of log-amount for named buyers, retail and credit notes; month and weekday shares; share of retail, credit and zero invoices; top 5/10/20% customer revenue share; the share of totals rounded to 100 k VND; VAT rate shares. Each histogram bin and rate gets Laplace noise (epsilon 1 per statistic) and bins with fewer than ten records are dropped. This is **not a formal differential-privacy guarantee** (about 20 statistics are released, the thresholding uses raw counts, and a few values are only rounded). Customer weights follow a log-normal whose sigma is fitted to the released concentration. The other four industries are parametric variants and are *not* calibrated to real data.

**Fidelity audit.** We compare company C01 (2025) with the real register (Table 2). Reference rows: bench v2 (WWI-based) and a naive generator. The last row compares two random halves of the real data, the best attainable.

| | JSD amount | JSD month | JSD weekday | Benford MAD | Top-10% share diff | C2ST AUC (LightGBM, record) | C2ST AUC (logistic, record) |
|---|---|---|---|---|---|---|---|
| VietRevAudit C01 | 0.010 | 0.0003 | 0.0007 | 0.012 | 0.148 | 0.84 | 0.50 |
| Bench v2 (WWI) | 0.602 | 0.008 | 0.053 | 0.051 | 0.590 | 1.00 | 1.00 |
| Naive | 0.274 | 0.006 | 0.005 | 0.063 | 0.643 | 0.97 | 0.94 |
| Real half vs half | 0.011 | 0.003 | 0.001 | 0.005 | 0.026 | 0.50 | 0.51 |

Marginals match the real data to within the noise floor of a real-vs-real split (JSD amount 0.010 vs 0.011), and a linear discriminator cannot tell the sets apart. **A gradient-boosted discriminator still can (AUC 0.84)**; the single most informative field is the amount (AUC 0.69 alone), through its fine-grained value structure. Customer concentration is also off (top-10% share differs by 0.15), and when a per-customer frequency feature is added the gradient-boosted discriminator separates the sets almost perfectly (AUC 0.9999; logistic 0.68). We report this rather than tune it away. DCR: the median distance from a synthetic record to the nearest real record is 0.89 standard units versus 0.36 for a held-out real record, and no synthetic record is an exact copy (exact-copy share 0.000), so we found no sign of memorisation. Note that DCR does not discriminate here: the naive generator scores 0.87, so DCR supports only the privacy claim, not fidelity.

## 5 Tasks and baselines

**T3: error detection.** Score every invoice; the auditor reviews the top B = 3% of invoices. Metrics: AUPRC, recall@B, precision@B, recall by code and level, and the flag rate on hard negatives. Methods: a **hand-written rule set** (10 rules), **Isolation Forest** (unsupervised), and **LightGBM** (supervised, early stopping on `val`) trained on cumulative evidence modalities LEDGER, +EINV, +DOCS, +POST (post-period credit notes and returns), +MASTER. The rule set was written *after* the injectors were designed, so its score is an optimistic upper bound and should not be read as the power of rules in practice. Three generator seeds at scale S; one at scale M.

*Table 3. Recall@3% (mean ± std over three seeds at scale S; single run at scale M).*

| Method | S test_temporal | S test_company | M test_temporal | M test_company |
|---|---|---|---|---|
| Rules (optimistic) | 0.882 ± 0.011 | 0.892 ± 0.002 | 0.874 | 0.865 |
| Isolation Forest | 0.141 ± 0.005 | 0.148 ± 0.005 | 0.123 | 0.124 |
| LGBM LEDGER | 0.156 ± 0.017 | 0.179 ± 0.012 | 0.168 | 0.167 |
| + EINV | 0.362 ± 0.014 | 0.192 ± 0.145 | 0.455 | 0.443 |
| + DOCS | 0.411 ± 0.044 | 0.086 ± 0.028 | 0.541 | 0.544 |
| + POST | 0.577 ± 0.036 | 0.248 ± 0.157 | 0.737 | 0.740 |
| + MASTER (all) | 0.826 ± 0.028 | 0.743 ± 0.042 | 0.876 | 0.865 |

Findings. (1) **Evidence modality matters more than the learner.** The same model rises from 0.17 to 0.88 as modalities are added; the ledger alone, which is what most public datasets provide, supports only weak detection. (2) **Master data and post-period data are indispensable for specific types**: fictitious customers (EXI-02) are caught almost only with master data (recall 0.99 at scale M versus at most 0.18 without), and cut-off fraud with post-period data. (3) **Generalization to unseen companies is fragile at small scale**: at S, intermediate models collapse on `test_company` (e.g. +DOCS 0.086), with high seed variance, while at M the gap to `test_temporal` nearly vanishes. Scale is therefore not a convenience but changes conclusions about robustness. (4) **Difficulty level is not monotone.** Recall by level at scale M for the full model is L1 0.89, L2 0.85, L3 0.88, so our intended L1 > L2 > L3 ordering holds only weakly for learned models; the designed L3 cases are not yet harder for models that see all modalities. We regard this as a defect of the level design, not as evidence that disguised fraud is easy. (5) **Hard negatives are flagged at 20-34%** by the full model, so the false-alert burden is real.

DOC-01 recall is 0.008 for the full model at M: document tampering does not exist in tabular sources, which is the purpose of the image modality.

**T1: documents.** For 150 untouched and 60 tampered invoices (scale S), we render the e-invoice as a PDF in one of three layouts, add scan-style noise at three levels, run the Tesseract-based extractor from our earlier work, and compare the read fields with the e-invoice. A document is flagged as tampered if any field differs.

*Table 4. T1 results (150 untouched and 60 tampered invoices, scale S, seed 0).*

| Noise | Field accuracy, untouched: no. / date / name / amount | Tamper recall L1 / L2 / L3 | False alarm on untouched |
|---|---|---|---|
| clean | 1.000 / 1.000 / 1.000 / 0.993 | 1.00 / 1.00 / 0.00 | 0.007 |
| medium | 1.000 / 0.993 / 0.993 / 1.000 | 1.00 / 1.00 / 0.00 | 0.013 |
| heavy | 0.953 / 0.987 / 1.000 / 0.987 | 1.00 / 1.00 / 0.00 | 0.000 |

Altered amounts (L1) and altered dates (L2) are all caught at every noise level, with at most 1.3% false alarms. The L3 tampering, a one-letter change in the buyer name, is **never** caught (recall 0.00): our name comparison accepts a fuzzy ratio of 0.9 or more, which tolerates exactly this kind of change, and we did not tune the threshold, since a stricter one would raise false alarms on OCR noise, which we did not measure. Overall tamper recall is therefore 0.67. These numbers are **optimistic**: the images are rendered by the same three layouts and one font family for which the OCR extractor was developed, so they say nothing about real scanned invoices; on heavy noise 4.7% of invoice numbers were not read at all and are routed to a human rather than counted as errors. The point of T1 is the interaction with T3: tampering is invisible to every tabular baseline (Section 5, DOC-01 recall below 0.02) and visible once the image is compared with the e-invoice.

## 6 Limitations

- **Single real source, single industry.** Fidelity is measured only for the calibrated fuel company; other industries are parametric guesses.
- **Distinguishable from real data.** A gradient-boosted discriminator reaches AUC 0.85; customer concentration is off. Synthetic-to-real transfer is not tested.
- **No expert validation.** Error types, levels and plausibility were designed by us. A study with practising auditors (labelling plausibility, real-vs-synthetic discrimination) is planned and **not** in this version.
- **Optimistic rules; unvalidated difficulty levels** (Finding 4).
- **Few seeds.** Three at scale S, one at scale M; standard deviations are crude.
- **Privacy.** The perturbed profile is not a formal DP guarantee, and the real company's consent for publication must be confirmed in writing.
- **T1 is in-distribution.** Images come from the renderer the OCR extractor was developed on; no real scans were tested. Subtle name tampering is missed.
- **Scope.** Revenue and receivables only; no sampling task results (T4) and no document-image release in this version; scale L is generated by the code but not evaluated.
- **Related work** citations still need a verification pass.

## 7 Conclusion

VietRevAudit provides multi-source revenue-audit data with typed, levelled misstatements and hard negatives, calibrated to real statistics with explicit reporting of where it falls short. Its main use is to measure which *evidence* a detector needs, and how conclusions about generalization change with scale.

## Reproducibility

```
python -m vietrevaudit.profile                      # needs real data; output profile is committed
python -m vietrevaudit.generate --scale S --seed 2026 --out data/vietrevaudit_v3_S
python -m vietrevaudit.benchmark --data data/vietrevaudit_v3_S
python -m vietrevaudit.fidelity                     # needs real data (local only)
python -m vietrevaudit.t1_docs --data data/vietrevaudit_v3_S
```
Seeds: S = 2026, 2027, 2028; M = 2026. Datasheet: `docs/paper/datasheet.md`.
