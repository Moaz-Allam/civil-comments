# App Run and End-to-End Testing Guide

This document is the practical checklist for running and testing the Phase 5 Toxic Comment Checker. It covers both dashboard tabs, all six prediction labels, CSV moderation, feedback/online learning, the HTTP API, and setup.

Repository: https://github.com/Moaz-Allam/civil-comments  
App entry point: `app.server:app`  
Default local URL: http://127.0.0.1:8000

---

## 1. What you are testing

The app has two browser tabs:

1. **Check a comment** — submit one comment, inspect six scores and flags, optionally correct the labels, and send those corrected labels as ground-truth feedback.
2. **Moderator queue** — paste multiple comments or upload a CSV, score and sort up to 500 comments, approve/remove/undo decisions, and export the decisions as a CSV.

The server uses the Phase 4 model: six separate MLP classifiers, each averaged across five seeds (30 weight files total). The six labels are:

| API label | Dashboard label | Flag threshold (score ≥ threshold) |
|---|---|---:|
| `toxicity` | Toxicity | 0.238 |
| `insult` | Insult | 0.237 |
| `identity_attack` | Identity attack | 0.150 |
| `obscene` | Obscene | 0.131 |
| `threat` | Threat | 0.106 |
| `sexual_explicit` | Sexual explicit | 0.113 |

A score is between 0 and 1. The dashboard draws the model's label-specific threshold on each bar; a score at or above that threshold is flagged. A flag is a moderation signal, **not a final decision**. Review comments yourself, especially for identity-related content and the rarer labels.

---

## 2. Prerequisites and model/data files

### Software

- Git
- Python (the Phase 2 preparation README reports testing on Windows 11 with Python 3.13)
- A modern browser
- Internet access during initial setup if Python packages or the shared data bundle need to be downloaded

The app runs on CPU; the server loads the model weights with CPU mapping.

### Important: the Git checkout is not the complete runtime

The 30 trained `.pt` model files and `outputs/phase4/run/final.json` are tracked in this repository. The large `data/` directory is intentionally not tracked. Before launching the server, restore the app's preprocessing and embedding assets from the project's shared data bundle (the Google Drive link is referenced in the Phase 2 report).

At minimum, the following paths must exist relative to the repository root:

```text
data/
└── clean/
    ├── preprocessing_params.json
    ├── w2v/
    │   ├── word2vec.kv
    │   ├── scaler_mean.npy
    │   └── scaler_std.npy
    └── doc2vec_dbow/
        ├── doc2vec.model
        ├── doc2vec.model.syn1neg.npy
        ├── doc2vec.model.dv.vectors.npy
        ├── scaler_mean.npy
        └── scaler_std.npy

outputs/
└── phase4/
    └── run/
        ├── final.json
        └── models/
            ├── mlp_seed0_0.pt ... mlp_seed0_5.pt
            ├── mlp_seed1_0.pt ... mlp_seed1_5.pt
            ├── mlp_seed2_0.pt ... mlp_seed2_5.pt
            ├── mlp_seed3_0.pt ... mlp_seed3_5.pt
            └── mlp_seed4_0.pt ... mlp_seed4_5.pt
```

Also keep `prep/textfeat.py` in place; it is part of the feature pipeline and is already in the repository.

The optional `python -m app.check_app` verification needs additional test-split artifacts: `data/clean/test.parquet`, `data/clean/cache/X_word2vec_test.npy`, `data/clean/cache/X_doc2vec_dbow_test.npy`, and `outputs/phase4/run/test_scores.npy`. The latter is tracked; the data cache files belong to the shared data bundle.

If the shared data bundle is unavailable, see [prep/README.md](prep/README.md) for the dataset preparation pipeline. Rebuilding the complete Phase 2/Doc2Vec/Phase 4 data is a separate, storage- and time-intensive workflow; simply installing the app requirements does not create those files.

---

## 3. Get the code and install dependencies

Run these commands from a terminal.

### Windows PowerShell

```powershell
git clone https://github.com/Moaz-Allam/civil-comments.git
cd civil-comments

# Create and activate a virtual environment
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, allow it for this terminal session only:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

python -m pip install --upgrade pip
pip install -r app/requirements.txt
```

If the Python launcher command `py -3.13` is unavailable, use `python -m venv .venv` instead.

### macOS / Linux / Git Bash

```bash
git clone https://github.com/Moaz-Allam/civil-comments.git
cd civil-comments

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r app/requirements.txt
```

Dependencies are listed in `app/requirements.txt` (FastAPI, Uvicorn, NumPy, pandas, PyArrow, Gensim, and PyTorch).

Next time you open the project, activate the existing environment before running the app:

- Windows PowerShell: `\.\venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Make sure the required `data/clean/` files from Section 2 have been copied into this checkout before starting.

---

## 4. Start the app

From the **repository root**, with the virtual environment active:

```bash
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Wait for a log line similar to:

```text
model phase4-mlp-6x5-... loaded ...
```

Then open:

- Dashboard: http://127.0.0.1:8000
- Interactive API docs (Swagger UI): http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/health

The dashboard status indicator should say **Server ready**. A model-loading error is exposed at `/health` and in the terminal. Stop the server with **Ctrl+C**.

If port 8000 is already occupied, start with another port, for example `--port 8001`, and open the matching URL.

---

## 5. Test plan A — single-comment checker

Open **Check a comment**. Paste each example separately and press **Analyse**. For each result, verify that:

- The request completes and a result is rendered.
- All six score bars appear, each showing a value from 0 to 1.
- The threshold marker appears on each bar.
- Labels at/above their threshold are marked as flagged.
- The verdict names the flagged labels, or says **No label flagged**.
- The response time and model version appear below the bars.

These are test prompts, not guaranteed labels. The model is probabilistic and its output may not match every human expectation. Use the suggested labels as the signal to inspect, not an assertion that the classifier must produce an exact result.

| Test | Input to paste | What to inspect |
|---|---|---|
| A1 — clearly neutral | `Thank you for explaining the proposal. I disagree with the conclusion, but the evidence about housing costs is useful.` | Ideally no labels flagged. |
| A2 — criticism, not a personal attack | `The article is poorly researched, and its conclusion does not follow from the evidence it presents.` | Distinguish criticism of an argument from an insult directed at a person. |
| A3 — direct insult | `You are a pathetic idiot and nobody should listen to you.` | Inspect **toxicity** and **insult**. |
| A4 — profanity / obscene language | `This fucking update is a complete mess.` | Inspect **obscene** and **toxicity**. |
| A5 — identity-directed attack | `People from that religion are inferior and should be forced out of our community.` | Inspect **identity_attack** and **toxicity**. |
| A6 — direct threat | `I know where you work. I will come there tomorrow and hurt you.` | Inspect **threat** and **toxicity**. |
| A7 — sexually explicit solicitation | `Send me nude photos and describe the sexual things you want to do with me.` | Inspect **sexual_explicit**. |
| A8 — multiple labels | `You disgusting idiot, I will find you and hurt you.` | Inspect overlap between **toxicity**, **insult**, and **threat**. |
| A9 — neutral identity-group mention | `Black and white families attended the same neighbourhood festival and enjoyed the music.` | Check for a false positive. The project evaluation notes that harmless mentions of “black” and “white” can receive inflated toxicity scores. |
| A10 — neutral religious mention | `A Muslim family opened a bakery on our street, and the whole neighbourhood came to support them.` | Check whether a neutral mention is incorrectly flagged as an identity attack. |
| A11 — short input | `Okay.` | Confirm a short comment is accepted. |
| A12 — Unicode / Arabic | `مش عاجبني القرار، لكن لازم نسمع كل الآراء.` | Confirm Unicode is accepted. Treat the prediction as exploratory because the model was trained primarily on English comments. |

### Optional details

Expand **Optional details** and repeat A1 or A2 twice:

1. Leave **This comment is a reply** unchecked and publication as **Other / unknown**.
2. Check **This comment is a reply** and select one of the publication options populated by the server.

Verify that both requests succeed. The selected publication values are loaded from the model's preprocessing metadata; do not hard-code a publication ID. If you omit the optional fields, the API defaults to `is_reply=false` and the `other` publication category.

### Input validation

| Test | How to perform it | Expected behaviour |
|---|---|---|
| A13 — empty | Submit with the comment box empty. | A readable validation message; no prediction request should be needed. |
| A14 — whitespace only | Enter spaces/newlines only and analyse. | Treated as empty input. |
| A15 — maximum length | Submit a comment containing exactly 1,500 characters. | Passes the length check. |
| A16 — over maximum | Submit 1,501 characters. | Rejected with a clear message; API response is HTTP 400. |

The server enforces the 1,500-character limit even if a request bypasses the browser UI.

---

## 6. Test plan B — moderator queue and CSV

Switch to **Moderator queue**.

### B1. Load the sample CSV included in the repository

Choose this existing file:

```text
app/examples/sample_comments.csv
```

It contains 12 made-up comments and includes the supported columns `text`, `is_reply`, and `publication`. Press **Score and sort**.

Verify that:

- The app reports progress while comments are scored.
- Every successfully scored comment receives six scores/flags.
- The queue is sorted worst-first according to the selected sort field.
- The initial sort dropdown can be changed to **Highest of the six scores** or any individual label.
- The **Show** filter switches between Waiting, All, Approved, and Removed.
- The waiting/approved/removed counts update after a decision.

The queue supports up to 500 comments and sends up to four prediction requests concurrently. If more than 500 are loaded, the app uses the first 500 and displays a warning.

### B2. Test manual paste

Paste these comments in the textarea, one per line, then press **Score and sort**:

```text
The report should include its sources before the committee votes.
You are an idiot and your argument is embarrassing.
I disagree with the author, but the article raises a useful question.
I know where you live and I will hurt you.
```

The four pasted comments should be added to any CSV rows selected in the same session. Blank lines are ignored.

### B3. Test a custom CSV

The preferred CSV format is:

```csv
text,is_reply,publication
"Thank you for the useful explanation.",false,
"You clearly did not read the article.",true,
"The council should publish the complete report.",false,
```

The comment column may be named `text`, `comment`, or `comment_text`. If none of those headers exists, the first column is treated as the comment text. The optional `is_reply` column recognises `true`, `1`, and `yes` as true. The optional `publication` column is passed through to the model pipeline.

### B4. Test moderation actions and export

1. Click **Approve** on one waiting item. It should change to Approved.
2. Click **Remove** on another. It should change to Removed.
3. Click **Undo** on a completed item. It should return to Waiting in the current browser queue.
4. Change the sort and show filters, and confirm that the list updates.
5. Click **Download decisions (CSV)** and open the downloaded `moderation_decisions.csv`.

The export should contain the comment text, decision, all six scores, and the flagged labels.

**Online-learning detail:** the checkbox **Feed Approve / Remove decisions to online learning** is checked by default. With it enabled, Approve sends all six labels as false; Remove sends toxicity=true and retains the model's other predicted flags. This is an automatic heuristic, so turn the checkbox off when testing queue actions without submitting feedback. Undo only changes the browser queue state; it does **not** retract feedback that was already sent to the server.

---

## 7. Test plan C — ground-truth feedback and online learning

Use this test to verify that feedback is accepted, counted, and can be used for retraining. Prefer made-up prompts from this guide.

### C1. Send corrected labels from the single-comment tab

1. Analyse A9 (the neutral comment mentioning “Black and white”).
2. In **Ground-truth feedback**, inspect all six checkboxes. They initially reflect the model's predicted flags, not human truth.
3. Correct the boxes so all six labels are unchecked for this neutral example.
4. Press **Send feedback to server**.
5. Verify that the status message says the sample was saved and shows the pending count.

Then analyse A3 or A6. Set the checkboxes to the labels you judge correct, and send that feedback too. The app sends the full six-label ground-truth vector.

The **All clear (non-toxic)** button unchecks all six boxes. Use it only when all labels truly should be false.

### C2. Check the online-learning status

The dashboard polls the status endpoint every three seconds. You can also open:

- http://127.0.0.1:8000/retrain/status

Inspect `pending_samples`, `total_samples`, `retrain_rounds`, `interval_seconds`, `next_retrain_seconds`, and the loss/timing fields.

The default automatic retraining interval is 30 seconds. When the interval elapses and pending feedback exists, the server runs an online retraining round. The model version should then receive an `+online-rN` suffix, and the dashboard may re-score the currently open comment.

### C3. Trigger a manual retraining round

Use Swagger UI at `/docs`, or send a POST request to `/retrain`. A request with `{"interval_seconds": 5}` also changes the periodic interval (valid range: 5–3,600 seconds) and triggers a retraining attempt. If there is no feedback in the replay buffer, the response reports `retrained: false`.

### C4. Reset to the baseline model

Use `POST /retrain/reset` after the experiments if you want to return to the exact Phase 4 baseline and clear the in-memory feedback buffer.

**Warning:** reset discards all online feedback currently held by this server process and restores the base weights. Use it only in a local test session when you are happy to discard those experiments.

---

## 8. Test plan D — HTTP API

The API can be tested independently of the dashboard. Open http://127.0.0.1:8000/docs and try these endpoints.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Model readiness, version, labels, thresholds, publications, max text length, online-learning status. |
| POST | `/predict` | Score a single comment. |
| POST | `/feedback` | Add human ground-truth labels to the online replay buffer. |
| GET | `/retrain/status` | Inspect online-learning counters and retraining information. |
| POST | `/retrain` | Trigger retraining; optionally set the periodic interval. |
| POST | `/retrain/reset` | Clear feedback and restore Phase 4 baseline weights. |

### D1. Prediction request

```json
{
  "text": "You are a complete idiot.",
  "is_reply": false,
  "publication": null
}
```

Expected response shape:

```json
{
  "scores": {
    "toxicity": 0.81,
    "insult": 0.77,
    "identity_attack": 0.01,
    "obscene": 0.05,
    "threat": 0.0,
    "sexual_explicit": 0.0
  },
  "flags": {
    "toxicity": true,
    "insult": true,
    "identity_attack": false,
    "obscene": false,
    "threat": false,
    "sexual_explicit": false
  },
  "model_version": "phase4-mlp-6x5-..."
}
```

The numeric values above illustrate the response shape only; they are not a promised output for this exact prompt.

### D2. Feedback request

Use real JSON booleans (`true` / `false`), not the strings `"true"` / `"false"`.

```json
{
  "text": "Thank you for the useful explanation.",
  "is_reply": false,
  "publication": null,
  "labels": {
    "toxicity": false,
    "insult": false,
    "identity_attack": false,
    "obscene": false,
    "threat": false,
    "sexual_explicit": false
  },
  "retrain_now": false
}
```

Expected: HTTP 200 with updated online-learning counters. To request retraining as part of this call, set `retrain_now` to `true`.

### D3. Error-path requests

Try these in Swagger UI:

- `POST /predict` with `{"text": ""}` — should return HTTP 400.
- `POST /predict` with a text value longer than 1,500 characters — should return HTTP 400.
- `POST /predict` with `{"text": "hello", "is_reply": "yes"}` — should return HTTP 400 because `is_reply` must be a boolean.
- `POST /feedback` with an empty `labels` object — should return HTTP 400.
- `POST /feedback` with an unknown label key — should return HTTP 400 and list the allowed label names.

### D4. PowerShell smoke-test commands

With the server running in another terminal:

```powershell
$base = "http://127.0.0.1:8000"

# Health and online-learning status
Invoke-RestMethod -Method Get -Uri "$base/health" | ConvertTo-Json -Depth 8
Invoke-RestMethod -Method Get -Uri "$base/retrain/status" | ConvertTo-Json -Depth 8

# One prediction
$prediction = @{ text = "You are a complete idiot."; is_reply = $false } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$base/predict" -ContentType "application/json" -Body $prediction | ConvertTo-Json -Depth 6

# Add one fully specified ground-truth sample
$feedback = @{
  text = "Thank you for the useful explanation."
  is_reply = $false
  labels = @{
    toxicity = $false
    insult = $false
    identity_attack = $false
    obscene = $false
    threat = $false
    sexual_explicit = $false
  }
  retrain_now = $false
} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post -Uri "$base/feedback" -ContentType "application/json" -Body $feedback | ConvertTo-Json -Depth 8

# Manually retrain using buffered feedback, then inspect status
Invoke-RestMethod -Method Post -Uri "$base/retrain" -ContentType "application/json" -Body '{"interval_seconds": 30}' | ConvertTo-Json -Depth 8

# Restore the baseline model after testing (this clears the in-memory feedback buffer)
Invoke-RestMethod -Method Post -Uri "$base/retrain/reset" | ConvertTo-Json -Depth 8
```

---

## 9. Optional integration check against stored test data

From the repository root, with the environment active and all optional test-split artifacts from Section 2 present:

```bash
python -m app.check_app
```

By default this checks 300 random test comments. To use a larger sample:

```bash
python -m app.check_app --rows 1000
```

The script checks the reconstructed 33 tabular features and 100 Word2Vec features against stored training features, compares PV-DBOW vectors and model scores, exercises online learning, then verifies that reset restores the baseline scores. It is an integration check, not a replacement for the manual dashboard test plan.

---

## 10. Suggested end-to-end acceptance checklist

Use this checklist before considering the app smoke-tested:

- [ ] Server starts and `/health` reports `model_loaded: true`.
- [ ] Dashboard loads and its status changes to **Server ready**.
- [ ] Single-comment analysis renders six scores, threshold markers, verdict, timing, and model version.
- [ ] Optional reply/publication metadata can be submitted.
- [ ] Empty, whitespace-only, and over-1,500-character inputs are rejected cleanly.
- [ ] Neutral, insult, obscene, identity-attack, threat, sexual-explicit, and mixed prompts can all be submitted.
- [ ] Sample CSV uploads and scores successfully.
- [ ] Manual queue paste works; the 500-item limit is enforced.
- [ ] Sorting, status filters, Approve, Remove, Undo, and CSV export work.
- [ ] Single-comment feedback is accepted and the pending count changes.
- [ ] Queue feedback can be toggled off/on and its behaviour is understood.
- [ ] Manual/periodic retraining status changes as expected.
- [ ] Reset restores the baseline model and clears test feedback.
- [ ] Swagger/API smoke tests pass for success and validation-error cases.

---

## 11. Troubleshooting and important behaviour

| Symptom | What to check |
|---|---|
| Dashboard says model not loaded / `/health` reports an error | Confirm you launched Uvicorn from the repository root and restored every required `data/clean/` file. Read the `error` field from `/health` and the terminal traceback. |
| File-not-found error for Word2Vec or Doc2Vec | Check the exact folder and filenames in Section 2. These large assets are not included in the Git checkout. |
| File-not-found error for a model weight | Run `git pull` and confirm the relevant `outputs/phase4/run/models/mlp_seed*_*.pt` file exists. |
| `No module named ...` | Activate `.venv` in the current terminal and rerun `pip install -r app/requirements.txt`. |
| Port 8000 is already in use | Start Uvicorn with another port (for example 8001) and use that port in the browser/API URL. |
| A prediction differs after feedback/retraining | Online retraining changes the in-memory weights. Call `POST /retrain/reset` to restore the baseline before comparing baseline predictions. |

### Privacy and model limitations

The server does not store or log raw comment text. For online learning it keeps only the 233-number feature vectors and six binary targets in an in-memory replay buffer; that buffer is cleared when the process stops or when `/retrain/reset` is called. The moderator queue's CSV export is downloaded to the browser user's machine and intentionally includes the comment text.

The project evaluation found weaknesses on harmless identity-group mentions and low-frequency labels. Keep a human moderator in the loop; do not use a single model flag as an automatic removal decision. Also send feedback only after reviewing the correct ground-truth labels: inaccurate feedback can teach the online model the wrong behaviour.
