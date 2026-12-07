# Design and rules fixed before the test set was scored

Written on 6 Dec 2026, after profiling the data and before training any model.

## Use case

A complaint arrives as free text: an email, a letter, a phone transcript, or a web form where the product field is
wrong. It needs to reach the right product team (credit cards, mortgages, debt collection and so on). The model
reads the text and either routes it automatically, when it is confident enough, or sends it to a person.

On CFPB's web form the consumer picks the product, so the label used here is the consumer's own choice. That label
is noisy; part of the error analysis checks how often a confident "error" is really a mis-filed complaint.

## Data

- **Source:** CFPB Consumer Complaint Database, complaints with a published narrative, from the Internet Archive's
  9 Dec 2025 capture of CFPB's official bulk file. CFPB stopped publishing narratives on 14 Aug 2026; today's
  official file has none. `complaintml/verify.py` compares every archived record with today's official file.
- **Window:** Sep 2023 to Jul 2025. CFPB's current product list starts in Aug 2023, so this gives 11 classes.
  Narratives appeared months after filing, and from Aug 2025 on they are incomplete at the capture date
  (`outputs/narrative_completeness.csv`).
- **Splits by date received:**
  - train: Sep 2023 to Dec 2024
  - validation: Jan to Feb 2025
  - test: Mar to Apr 2025
  - monitoring replay: May to Jul 2025
- **De-duplication:** texts that are the same after lower-casing and removing non-letters count once per split. A
  validation or test text already seen in an earlier split is removed. The replay keeps repeats, because production
  would see them.
- **Class cap:** credit reporting is about 64% of training-period complaints. For training only, each class is
  capped at 40,000 complaints. Probabilities can be corrected back to the natural mix with a logit shift (prior
  correction).

## Models

1. TF-IDF (word 1-2 grams) + multinomial logistic regression; C from {1, 4}.
2. DistilRoBERTa-base fine-tuned for 2 epochs (head 128 + tail 126 tokens). The best checkpoint is chosen by
   macro-F1 on 20,000 validation complaints.

## Rules

- **Every choice is made on validation:** C, prior correction on or off, temperature, routing threshold, and the
  model itself.
- **Promotion:** the model with the higher validation macro-F1, so every product team counts equally.
- **Routing threshold:** the lowest confidence at which validation complaints sent automatically are 95% correct.
- **The test months are scored once,** after both models are registered.
- **Monitoring alert lines:**
  - PSI of the predicted mix > 0.20;
  - auto-routed share down > 10 points;
  - unseen-word share up > 2 points;
  - accuracy down > 3 points for 2 weeks running;
  - weeks with fewer than 200 complaints are not judged.

## Changes after the plan (recorded, not hidden)

- **Monitoring reference.** The first replay built its reference from the de-duplicated validation set while the
  replay stream kept repeats. It was rebuilt from the raw Jan-Feb 2025 window, matching the stream. The first run's
  summary is kept in `outputs/monitoring_summary_first_run_dedup_reference.json`.
- **Diagnostics added after seeing the alerts:** `complaintml/mix_check.py` (true vs predicted product mix) and
  `complaintml/dip_check.py` (what caused the early-May accuracy dip). They explain alerts; they did not change any
  model, threshold or alert line.
- **A missing rule:** the stress replay showed there is no volume check. It is listed in the README as needed, but it
  was not added and re-run, so no result is claimed for it.
