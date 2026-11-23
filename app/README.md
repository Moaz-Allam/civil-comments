# Toxic Comment Checker: the Phase 5 app

A local client/server application around the Phase 4 model, built as designed in Section 5 of
`Phase4_Design_Report.pdf`.

- **Server** (`server.py`, FastAPI): loads the model files once, then answers `POST /predict` and `GET /health`.
- **Dashboard** (`static/`): a web page with two tabs.
  - **Check a comment**: type or paste one comment, press **Analyse**, see the six scores and the flagged labels.
  - **Moderator queue**: paste comments (one per line) or upload a CSV, then **Score and sort**. The list is sorted
    worst first; press **Approve** or **Remove** on each, and download the decisions as a CSV.
- Everything runs on your laptop. Comments are never stored or logged by the server, and moderator decisions
  live only in the browser tab until you download them.

## What is in this folder

| File | What it does |
| --- | --- |
| `server.py` | The API and the page server |
| `pipeline.py` | Turns a comment into the 233 inputs, exactly as in training (cleaning, text statistics, Word2Vec, PV-DBOW, scaling) |
| `model.py` | Loads the 30 networks (6 labels × 5 seeds), averages them and applies the cuts |
| `static/index.html`, `app.js`, `style.css` | The dashboard |
| `check_app.py` | Checks that the app rebuilds the training inputs and scores on real test comments |
| `examples/sample_comments.csv` | Twelve made-up comments to try the moderator queue |
| `requirements.txt` | The Python packages |

## 1. Check the model files are in place

The server reads these files from the project folder. `data/` is not in git (it is on Google Drive), so make sure
your `civil-comments` folder has them:

```
data/clean/preprocessing_params.json
data/clean/w2v/word2vec.kv              data/clean/w2v/scaler_mean.npy        data/clean/w2v/scaler_std.npy
data/clean/doc2vec_dbow/doc2vec.model   data/clean/doc2vec_dbow/doc2vec.model.syn1neg.npy
data/clean/doc2vec_dbow/doc2vec.model.dv.vectors.npy                            (711 MB, opened without reading it into memory)
data/clean/doc2vec_dbow/scaler_mean.npy data/clean/doc2vec_dbow/scaler_std.npy
outputs/phase4/run/final.json
outputs/phase4/run/models/mlp_seed0_0.pt … mlp_seed4_5.pt   (30 files)
prep/textfeat.py
```

## 2. Set up Python (once)

Open the `civil-comments` folder in VS Code, then **Terminal → New Terminal**, and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r app/requirements.txt
```

If VS Code asks which interpreter to use, pick the one in `.venv`. Next time, only run `source .venv/bin/activate`.

## 3. Start the app

From the `civil-comments` folder, with `.venv` active:

```bash
python -m uvicorn app.server:app --port 8000
```

Wait for the line `model phase4-mlp-6x5-… loaded`, then open **http://localhost:8000** in your browser.
The dot at the top right of the dashboard turns green when the server is ready. Stop the server with **Ctrl+C**.

## 4. Optional: check the app against training

```bash
python -m app.check_app
```

It scores 300 random test comments and compares them with the stored training features and the Phase 4 test
scores. The 33 tabular features and the 100 Word2Vec numbers should match exactly. The PV-DBOW numbers and
the scores only match closely, because Doc2Vec inference is random (training used a different random draw).

## The API

`POST /predict` with a JSON body:

| Field | Type | Required | Default |
| --- | --- | --- | --- |
| `text` | string | yes | (empty text is an error) |
| `is_reply` | boolean | no | `false` |
| `publication` | string or null | no | the "other" publication |

Reply:

```json
{
  "scores": {"toxicity": 0.81, "insult": 0.77, "identity_attack": 0.01, "obscene": 0.05, "threat": 0.0, "sexual_explicit": 0.0},
  "flags":  {"toxicity": true, "insult": true, "identity_attack": false, "obscene": false, "threat": false, "sexual_explicit": false},
  "model_version": "phase4-mlp-6x5-…"
}
```

A label is flagged when its score is at or above its cut (from `final.json`): toxicity 0.238, insult 0.237,
identity attack 0.150, obscene 0.131, threat 0.106, sexual explicit 0.113.

Errors return HTTP 400 with `{"detail": "message"}`: empty text, text over 1,500 characters, or a wrong field.
`GET /health` returns whether the model is loaded, its version, the cuts and the publication ids.
FastAPI also serves interactive API documentation at **http://localhost:8000/docs**.

Try it from the terminal while the server runs:

```bash
curl -s localhost:8000/predict -H 'Content-Type: application/json' -d '{"text": "You are a complete idiot."}'
```

## Notes

- **Same answer every time.** Doc2Vec inference is random, so the server fixes its seed for every comment.
- **One comment at a time.** Requests are scored one after another (a lock), which is still a few
  milliseconds each; the moderator queue sends four at a time and waits.
- **Limits.** The scores are advice. Harmless comments that mention some identity groups (above all "white" and
  "black") get scores that are too high, and the four rare labels are often wrong (Phase 4 report, Section 5.6).
  The app never removes a comment by itself.
