# Routing consumer finance complaints from their text: model, API and monitoring

**Python · PyTorch · Hugging Face Transformers (DistilRoBERTa) · scikit-learn · FastAPI · Docker · GitHub Actions**

![Routing trade-off](outputs/fig_routing.png)

## The question

In 2025 the CFPB received 400,000-560,000 consumer complaints in most months (`outputs/narrative_completeness.csv`) about credit reports, debt collectors, banks, cards,
loans and money transfers. Banks, regulators and complaint desks face the same task: a complaint arrives as free text
(an email, a letter, a call transcript, or a web form with the wrong box ticked) and has to reach the right product
team.

1. How well can a model read a complaint and name the product it is about?
2. Is a fine-tuned transformer worth its cost over a classic TF-IDF model?
3. Which complaints can be routed automatically, and which should a person check?
4. Once the model is live, how would anyone know it has stopped working?

## Answer

- **85% of complaints are routed correctly from the text alone.** On two months the models never saw (Mar-Apr 2025,
  89,427 complaints), the fine-tuned DistilRoBERTa model named the right one of 11 products 85.3% of the time
  (95% CI 85.1-85.5%). A TF-IDF + logistic regression baseline reached 83.9%.
- **The transformer is better, but only modestly.** It was +1.4 points more accurate (95% CI +1.2 to +1.6) and ahead
  on all 11 products. Its macro-F1 (every product counts equally) was 0.709 vs 0.677. It also costs much more
  to run: see [Serving](#serving).
- **Three in four complaints can go straight through.** Routing automatically only when the model's (calibrated)
  confidence is at least 0.81 sends 75.0% of complaints straight to a team, and 93.8% of those land in the right
  place. The rest go to a person. The threshold was set on validation data to give 95%; it gave 93.8% on the test
  months because the model is slightly overconfident in the 60-90% range.
- **Many "errors" are complaints that belong to two products.** 36% of all errors are debt collection mistaken for
  credit reporting, or the reverse: a debt that appears on a credit report fits both. When the model says "credit
  reporting" but the consumer picked another product, the issue the consumer chose mentions a credit report in
  12.9% of cases, against 1.1% for correctly routed complaints from those products.
- **Monitoring:** a weekly replay of May-Jul 2025 (345,157 complaints) kept 88.8% mean accuracy against 90.7% in
  the reference window. Its alerts were then explained with the labels: a real rise in credit-reporting complaints
  (64% to 80%), and a two-week dip to 83.0% caused by 23 repeated form letters. A stress replay of incomplete months
  showed the monitor had no volume check. See [Monitoring](#monitoring).

## Data

| | |
|---|---|
| Source | CFPB Consumer Complaint Database, the official bulk file `complaints.csv.zip` |
| Copy used | The Internet Archive's capture of that file on **9 Dec 2025** (1.64 GB; 12,311,715 complaints; SHA-256 in `outputs/ingest_report.json`) |
| Why an archive | CFPB stopped publishing complaint narratives on **14 Aug 2026**; the official file downloaded on 6 Dec 2026 has no narrative column. In its 14 Aug 2026 notice, CFPB said it considers narratives already published to be in the public domain for Freedom of Information Act purposes. |
| Check | Every archived complaint was looked up in CFPB's official file of 6 Dec 2026 (`complaintml/verify.py`). 99.95% were found, and for those, product, issue and date received match 100%, company 99.88% (renames), and the company's response 99.6%. The remaining differences are complaints that were "In progress" at the capture and have closed since. |
| Licence | CFPB publishes the database under CC0 (the API reports `"license": "CC0"`); U.S. government work |

**Window and splits** (`docs/PLAN.md`, written before any model was trained):

- **Window:** Sep 2023 to Jul 2025. CFPB's current list of 11 products starts in Aug 2023.
- **Missing recent narratives:** narratives were published months after filing. At the capture date they covered
  26-28% of web complaints in every month through Jul 2025, then 22% (Aug), 16% (Sep) and 5% (Oct), so later months
  are incomplete (`outputs/narrative_completeness.csv`).
- **Splits by date received:**
  - train: Sep 2023 to Dec 2024
  - validation: Jan to Feb 2025
  - test: Mar to Apr 2025
  - monitoring replay: May to Jul 2025
- **Repeats.** 43% of training-period narratives (425,376 of 980,503) repeat another narrative once case,
  punctuation and digits are ignored, mostly templated credit-report dispute letters. Each text counts once per
  split, and validation or test texts already seen in an earlier split are removed. Otherwise the test would reward
  memorising letters. The replay keeps repeats, as production would see them.
- **Imbalance.** Credit reporting is 64% of training-period complaints. Training uses at most 40,000 per product
  (222,374 complaints). The models' probabilities are then shifted back to the real product mix (a logit
  adjustment by log prior ratio), and validation showed this helps.

## Method

| Stage | What | Where |
|---|---|---|
| Ingest | Stream the 7.5 GB CSV in chunks, check the schema, dates and IDs, write Parquet | `complaintml/ingest.py` |
| Verify | Compare with CFPB's current official file | `complaintml/verify.py` |
| Prepare | Labels, cleaning, de-duplication, time split, class cap | `complaintml/prepare.py` |
| Baseline | TF-IDF on word 1-2 grams (200,000 features) + multinomial logistic regression; C chosen on validation | `complaintml/baseline.py` |
| Transformer | DistilRoBERTa-base fine-tuned 2 epochs on an RTX 4060 laptop GPU (53 min). Long complaints keep their first 128 and last 126 tokens; the best checkpoint is picked on validation | `complaintml/transformer.py` |
| Calibrate | Prior correction on or off, then temperature scaling, then the routing threshold: all chosen on validation | `complaintml/train.py`, `complaintml/evaluate.py` |
| Select | Rule fixed in advance: the higher validation macro-F1 is promoted (DistilRoBERTa 0.747 vs 0.712) | `complaintml/train.py` |
| Registry | Each model version is stored with a card: labels, calibration, threshold, metrics, training-data hash | `complaintml/registry.py`, `models/` |
| Serve | FastAPI service (real time) and a chunked batch job | `serve/app.py`, `serve/batch_score.py` |
| Monitor | Weekly replay with label-free drift checks and delayed-label accuracy | `complaintml/monitor.py`, `complaintml/replay.py` |

`python pipeline.py all` runs every stage in order; each writes a JSON report next to its output.

## Results on the test months (Mar-Apr 2025, 89,427 complaints)

| | TF-IDF + logistic regression | **DistilRoBERTa (promoted)** |
|---|---:|---:|
| Accuracy | 83.9% (83.7-84.2) | **85.3%** (85.1-85.5) |
| Macro-F1 | 0.677 (0.670-0.684) | **0.709** (0.702-0.716) |
| Calibration error (ECE) | 0.033 | **0.023** |
| Routing threshold (set on validation) | 0.862 | 0.81 |
| Share routed automatically | 68.1% | **75.0%** |
| Accuracy of auto-routed complaints | 93.7% | 93.8% |

Intervals are 95% bootstrap intervals over complaints. Macro-F1 was 0.747 on validation and 0.709 on test: the test
months are harder, and choosing on validation flatters it a little.

![F1 by product](outputs/fig_per_class.png)

- **Products:** strongest on credit reporting (F1 0.92) and mortgages (0.87). Weakest on "debt or credit management"
  (0.32), the smallest product (397 test complaints): most of them read like debt collection or credit reporting
  complaints.
- **Where the errors go** (row = the product the consumer chose):

![Confusion matrix](outputs/fig_confusion.png)

![Calibration](outputs/fig_calibration.png)

## Serving

- **Registry.** Each trained model is saved under `models/<name>/<version>/` with a `card.json` (data window,
  validation and test scores, prior correction, temperature, routing threshold, file hashes). `models/production.json`
  names the version in use, and the training stage promotes a version only if it has the best validation macro-F1.
- **API** (`serve/app.py`, FastAPI). `GET /health`, `GET /model` (the production card) and `POST /predict`
  (up to 64 texts, 20-20,000 characters each). It returns the product, the calibrated confidence, the route
  (`auto` or `human_review`) and the top 3 products. Invalid input gets a 422. Each prediction is logged to
  `logs/predictions.jsonl` with the model version, time, length, product, confidence and route, but not the text,
  since complaints can contain personal details.
- **Batch** (`serve/batch_score.py`). Scores a CSV in chunks and sends texts too short to classify to human review.
- **Packaging.** A `Dockerfile` (CPU-only PyTorch) and a GitHub Actions workflow (`.github/workflows/ci.yml`) that
  runs the unit tests and builds the image on every push, then checks that the service's code imports inside it.
  Both jobs pass. The trained weights are too large for the repository (only the model cards are kept), so the CI
  image is not started; to serve from Docker, build the image after running the pipeline, which creates them.

Speed on a laptop CPU (`serve/benchmark.py`, `outputs/latency.json`). The test texts are random, with a median of
899 characters. In-process runs use 4 threads; the HTTP check starts the real service and sends 100 single-text
requests to it:

| | TF-IDF + LR | DistilRoBERTa |
|---|---|---|
| One text, median | 0.5 ms | 70.1 ms |
| One text, 95th percentile | 0.9 ms | 92.3 ms |
| Throughput, 1,000 texts in one call | 4,434 / s | 17.9 / s |
| Through HTTP, median (95th) | | 67.0 ms (94.0 ms) |

The transformer is about 140 times slower but is 1.4 points more accurate and sends 7 points more complaints to
the automatic route at about the same accuracy (75.0% vs 68.1%, at 93.8% vs 93.7%). The replay's
normal months, May-Jul 2025, had 345,157 narrated complaints, about 2.6 a minute, so 18 a second on one CPU is far more than enough. The baseline stays registered as a fallback.

## Monitoring

`complaintml/replay.py` plays later months through the production model one week at a time, as if they were live
traffic, and checks each week against a reference window (the raw validation months, Jan-Feb 2025). Labels are used
only for the accuracy check, which in practice would run weeks later, once complaints are closed.

| Check | Alert when | Why |
|---|---|---|
| Predicted product mix | PSI > 0.20 vs the reference | the inputs or the model changed (needs no labels) |
| Share routed automatically | more than 10 points below the reference | confidence dropped, so reviewers get more work |
| Unknown words (out of the TF-IDF vocabulary) | more than 2 points above the reference | new language or broken text |
| Accuracy (delayed labels) | more than 3 points below the reference for 2 weeks running | the real quality check |

Weeks with fewer than 200 complaints are skipped. Results (`outputs/monitoring_summary.json`):

| | Normal: May-Jul 2025 | Stress: Aug-Oct 2025 (incomplete narratives) |
|---|---|---|
| Complaints | 345,157 | 217,768 |
| Mean weekly accuracy (reference 90.7%) | 88.8% (lowest 82.9%) | 88.2% (lowest 84.3%) |
| Mean auto-routed share (reference 73.9%) | 81.3% | 82.0% |
| Weeks with a mix alert | 14 of 14 | 14 of 14 |
| Weeks with an accuracy alert | 2 | 3 |
| Auto-share or unknown-word alerts | 0 | 0 |

![Monitoring replay](outputs/fig_monitoring.png)

What the alerts meant, checked against the labels afterwards:

- **The mix alert was a real shift, not a model fault.** Credit reporting rose from 64.4% of complaints in the
  reference window to 80.5% in May-Jul; the *true* product mix moved by PSI 0.451, about as much as the predicted mix
  (`complaintml/mix_check.py`, `outputs/mix_check.json`). The rule did its job, but a real change in what people
  complain about and a broken model raise the same alert, so a mix alert means "look", not "roll back".
- **The early-May accuracy dip came from form letters.** Accuracy was 83.0% over 5-18 May (June: 90.3%). 4,739 of
  the 8,234 errors in those two weeks came from just 23 texts, each submitted 10 or more times; in June it was 3,238
  of 10,925. The biggest error type was credit reporting routed to debt collection (4,460 errors, against 2,912 in
  all of June) (`complaintml/dip_check.py`, `outputs/dip_check.json`). A template sent in bulk counts at most once
  in training (text is de-duplicated) but hundreds of times in a live week, so it can sink that week's score.
- **The stress test found a gap.** In Aug-Oct 2025 the file holds fewer and fewer narratives (CFPB had not finished
  publishing them when the archive was taken), and weekly volume fell from about 27,000 to 2,000-5,000. No check
  fired on it, because the monitor has no volume rule. A production version needs one (for example, alert when a
  week's volume is below half the reference), since an incomplete feed is otherwise silent.
- **A mistake in my first run:** the reference was built from the de-duplicated validation set, while the replay kept
  repeats, so the alerts compared unlike data. The reference now comes from the raw window, the same as the stream.
  The first run's summary is kept in `outputs/monitoring_summary_first_run_dedup_reference.json`.

## Limits

- **The label is the consumer's own choice** of product, and products overlap. A model can't be scored above the
  agreement between how people file and what they write.
- **Web complaints only, with consent to publish.** Narratives exist only for web complaints whose author agreed to
  publication (about 27% of web complaints). Emails, letters and call transcripts may read differently.
- **One test window** (Mar-Apr 2025). The replay adds three more months, but CFPB's product list could change again.
- **Redactions.** CFPB replaces names, dates and account numbers with XXXX, and the model learns from text with those
  gaps.

## Reproduce

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
# data: the archived file into data\raw_archive_2025-12-09\, today's official file into data\raw\ (see Data)
.venv\Scripts\python pipeline.py all          # about 2.5 hours on a laptop with an RTX 4060
.venv\Scripts\python -m complaintml.report    # figures and error analysis
.venv\Scripts\python serve\benchmark.py       # latency
.venv\Scripts\python -m pytest tests          # unit tests, no data or GPU needed
```

Data downloads:

- archived file: `https://web.archive.org/web/20251209002532id_/https://files.consumerfinance.gov/ccdb/complaints.csv.zip`
- current official file: `https://files.consumerfinance.gov/ccdb/complaints.csv.zip`

## Data and licences

| Data | Source | Licence |
|---|---|---|
| Consumer Complaint Database (with narratives), capture of 9 Dec 2025 | [CFPB](https://www.consumerfinance.gov/data-research/consumer-complaints/) via the [Internet Archive](https://web.archive.org/web/20251209002532/https://files.consumerfinance.gov/ccdb/complaints.csv.zip) | CC0 / public domain (U.S. government work) |
| Consumer Complaint Database, 6 Dec 2026 (no narratives), for the provenance check | [CFPB](https://files.consumerfinance.gov/ccdb/complaints.csv.zip) | CC0 |
| DistilRoBERTa-base | [Hugging Face, `distilbert/distilroberta-base`](https://huggingface.co/distilbert/distilroberta-base) | Apache 2.0 |

CFPB's own caveat applies: the database "is not a statistical sample of consumers' experiences in the marketplace".
