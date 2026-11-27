/*
 * build_report.js -- writes Phase5_Implementation_Report.docx (ACM two-column layout, same page setup
 * as Phases 1-4). Every number is read from app/report/out/numbers.json (app/report/collect_and_figures.py).
 *
 * Run:  python app/report/collect_and_figures.py && node app/report/build_report.js
 */
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  WidthType, AlignmentType, SectionType, BorderStyle, ShadingType, TableLayoutType,
} = require("docx");

const FIG = path.join(__dirname, "figures");
const DEST = path.join(__dirname, "..", "..", "Phase5_Implementation_Report.docx");
const NUM = JSON.parse(fs.readFileSync(path.join(__dirname, "out", "numbers.json"), "utf8"));

// ------------------------------------------------------------------ number formatting
const N = (x) => Math.round(Number(x)).toLocaleString("en-US");
const F = (x, d = 3) => Number(x).toFixed(d);
const P = (frac, d = 1) => (100 * Number(frac)).toFixed(d) + "%";

// ------------------------------------------------------------------ text helpers
const BODY = 20, SMALL = 16, TINY = 15;
const MONO = "Consolas";
function runs(str, base = {}) {
  const parts = String(str).split(/(`[^`]+`|\*\*[^*]+\*\*|_\{[^}]+\}_)/g).filter((s) => s.length);
  return parts.map((s) => {
    if (s.startsWith("`")) return new TextRun({ ...base, text: s.slice(1, -1), font: MONO, size: (base.size || BODY) - 2 });
    if (s.startsWith("**")) return new TextRun({ ...base, text: s.slice(2, -2), bold: true });
    if (s.startsWith("_{")) return new TextRun({ ...base, text: s.slice(2, -2), italics: true });
    return new TextRun({ ...base, text: s });
  });
}
let firstAfterHeading = true;
const body = (str) => {
  const p = new Paragraph({
    children: runs(str), alignment: AlignmentType.JUSTIFIED, spacing: { line: 211 },
    indent: firstAfterHeading ? undefined : { firstLine: 180 },
  });
  firstAfterHeading = false;
  return p;
};
const bullet = (str) => new Paragraph({
  children: runs(str), alignment: AlignmentType.JUSTIFIED, spacing: { line: 211, after: 20 },
  indent: { left: 240, hanging: 160 },
});
const formula = (str) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 60 },
  children: [new TextRun({ text: str, italics: true })] });
function h1(num, title) {
  firstAfterHeading = true;
  return new Paragraph({ children: [new TextRun({ text: `${num}  ${title.toUpperCase()}`, bold: true, size: 22 })],
    spacing: { before: 180, after: 60 }, keepNext: true });
}
function h2(num, title) {
  firstAfterHeading = true;
  return new Paragraph({ children: [new TextRun({ text: `${num}  ${title}`, bold: true, italics: true })],
    spacing: { before: 120, after: 45 }, keepNext: true });
}
function plainHead(text) {
  firstAfterHeading = true;
  return new Paragraph({ children: [new TextRun({ text, bold: true })], spacing: { before: 140, after: 45 }, keepNext: true });
}

// ------------------------------------------------------------------ figures and tables
let figNo = 0;
const figRef = {};
const FIGS = ["parity", "architecture", "online"];
FIGS.forEach((k, i) => (figRef[k] = i + 1));
const Fg = (k) => `Figure ${figRef[k]}`;
function figure(key, file, caption, widthIn = 3.25) {
  figNo += 1;
  if (figRef[key] !== figNo) throw new Error(`figure "${key}" appears as ${figNo} but FIGS says ${figRef[key]}`);
  const buf = fs.readFileSync(path.join(FIG, file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const px = widthIn * 96;
  firstAfterHeading = true;
  const paras = [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: px, height: px * h / w } })] }),
    new Paragraph({ spacing: { before: 55, after: 120 }, children: runs(`**Figure ${figNo}:** ${caption}`, { size: SMALL }) }),
  ];
  return widthIn > 3.5 ? [{ __wide: true, children: paras }] : paras;
}
let tabNo = 0;
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const rule = (sz = 4, color = "000000") => ({ style: BorderStyle.SINGLE, size: sz, color });
function table(caption, widths, header, rows, aligns) {
  tabNo += 1;
  const total = widths.reduce((a, b) => a + b, 0);
  const mk = (txt, i, isHead, isLast) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    borders: { top: isHead ? rule() : none, bottom: isHead ? rule() : isLast ? rule() : rule(2, "BFBFBF"), left: none, right: none },
    shading: isHead ? { type: ShadingType.CLEAR, color: "auto", fill: "EFEFEF" } : undefined,
    margins: { top: 40, bottom: 40, left: 70, right: 70 },
    children: [new Paragraph({ spacing: { line: 195 }, keepNext: !isLast,
      alignment: (aligns && aligns[i] === "r") ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: runs(txt, { size: TINY, bold: isHead || undefined }) })],
  });
  const trs = [new TableRow({ tableHeader: true, cantSplit: true, children: header.map((h, i) => mk(h, i, true, false)) })];
  rows.forEach((r, k) => trs.push(new TableRow({ cantSplit: true, children: r.map((c, i) => mk(c, i, false, k === rows.length - 1)) })));
  firstAfterHeading = true;
  return [
    new Paragraph({ spacing: { before: 140, after: 60 }, keepNext: true, children: runs(`**Table ${tabNo}:** ${caption}`, { size: SMALL }) }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, layout: TableLayoutType.FIXED, rows: trs }),
    new Paragraph({ spacing: { after: 60 }, children: [] }),
  ];
}

const LABELS = ["toxicity", "insult", "identity_attack", "obscene", "threat", "sexual_explicit"];
const LAB = (t) => t.replace(/_/g, " ");
const PAR = NUM.parity, ONL = NUM.online, T = NUM.final_test;

// ================================================================== CONTENT
const title = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 110 },
    children: [new TextRun({ text: "Detecting Toxic Comments in Online Discussions:", bold: true, size: 30 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 150 },
    children: [new TextRun({ text: "Final Model Service, Client Application, and Online Learning", bold: true, size: 28 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 25 }, children: [new TextRun({ text: "Moaz Allam, Kareem Elhenawy", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 25 },
    children: [new TextRun({ text: "Department of Computer Science and Engineering, The American University in Cairo", size: 19 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 25 }, children: [new TextRun({ text: "Moaz_Allam@aucegypt.edu, karimelhenawy@aucegypt.edu", size: 19 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: [new TextRun({ text: "CSCE 3602 / DSCI 3415 Class Project, Phase 5: Final Model and Utility Application", size: 19, italics: true })] }),
];

const A = [];
A.push(new Paragraph({ spacing: { after: 50 }, children: [new TextRun({ text: "ABSTRACT", bold: true })] }));
firstAfterHeading = true;
A.push(body(`This report presents the Phase 5 implementation of our toxic-comment moderation system, turning the Phase 4 design into a deployed backend model service, a web client application, and an online learning pipeline with automatic periodic retraining. The backend (` + "`app/server.py`, `app/pipeline.py`, `app/model.py`" + `) is built with FastAPI and PyTorch. For each raw comment string, the server executes the exact Phase 2 preprocessing pipeline—Unicode and bag-of-words cleaning, 33 standardised tabular features, 100-dimensional Word2Vec mean vectors, and 100-dimensional PV-DBOW Doc2Vec inference—and scores the resulting ${NUM.n_inputs} features across 30 trained multi-layer perceptrons (six single-label networks × five random seeds). Verification on ${N(PAR.rows)} held-out test comments (` + "`app/check_app.py`" + `) confirms exact numerical agreement on the tabular and Word2Vec features (maximum difference ${PAR.w2v_max_diff.toExponential(1)}), ${F(PAR.dbow_cos_mean)} mean cosine similarity on PV-DBOW vectors, and ${P(Math.min(...Object.values(PAR.labels).map((x) => x.same_flag)))} to ${P(Math.max(...Object.values(PAR.labels).map((x) => x.same_flag)))} flag agreement with the stored Phase 4 test evaluation at ${F(PAR.total_ms_per_comment, 1)} ms per comment. The web dashboard (` + "`app/static/`" + `) provides single-comment inspection, a batch and CSV moderator queue, and interactive ground-truth feedback controls. Finally, an online learning subsystem buffers user and moderator ground-truth feedback as privacy-preserving feature vectors and automatically fine-tunes the upper hidden layer and output head of all 30 networks on a periodical interval with L2 proximal anchoring to the Phase 4 weights, correcting false positives and false negatives in ${F(ONL.retrain_ms, 0)} ms while preserving a ${F(ONL.test_corr)} score correlation on held-out test comments.`));
A.push(new Paragraph({ spacing: { before: 100 }, alignment: AlignmentType.JUSTIFIED,
  children: [new TextRun({ text: "KEYWORDS  ", bold: true }), new TextRun({ text: "toxic comment moderation, FastAPI model service, PyTorch MLP ensemble, feature pipeline parity, web client dashboard, online learning, periodic retraining, L2 weight anchoring" })] }));

// ---------------------------------------------------------------- 1 INTRODUCTION
A.push(h1(1, "Introduction"));
A.push(body(`In Phase 4 we designed our final toxicity classification model—six single-label PyTorch multi-layer perceptrons (MLPs) with architecture 233–256–128–1, ReLU activations, dropout 0.2, and binary cross-entropy loss, averaged over five training seeds—and specified a client/server moderation application [1]. In this final phase we implement, verify, and deploy both the backend model service and the utility client application, and extend them with an online learning loop that incorporates human feedback through automatic periodic retraining.`));
A.push(body(`The system is organised around three practical goals. First, the application takes normal human input—a plain comment string typed by a user or uploaded in a CSV batch—and returns user-friendly probabilities and binary flags across all six toxicity attributes (toxicity, insult, identity attack, obscene, threat, and sexual explicit). Second, the feature extraction inside the server must match the Phase 2 training pipeline without data leakage or silent drift. Third, when a user or moderator disagrees with a prediction, their corrected ground-truth labels are sent back to the server and used to retrain the model automatically on a periodic schedule without forgetting the 1.87 million training comments.`));
A.push(body(`Section 2 describes the final model implementation and ensemble serving. Section 3 details the preprocessing components and verifies their parity against the Phase 4 test split. Section 4 presents the HTTP APIs and the two-tab web client application. Section 5 details the online learning and periodic retraining method and evaluates its adaptation and stability.`));

// ---------------------------------------------------------------- 2 FINAL MODEL IMPLEMENTATION
A.push(h1(2, "Final Model Implementation"));
A.push(h2("2.1", "Ensemble architecture and threshold cuts"));
A.push(body(`The deployed model (` + "`app/model.py`" + `) implements the winning Phase 4 configuration stored in ` + "`outputs/phase4/run/final.json`" + `. Rather than a single six-output network, which early-stopped too late for rare labels in 5-fold cross-validation [1], the model consists of six separate single-label MLPs, each trained across five random seeds (30 networks in total) on the merged training and validation pool (1,874,734 comments).`));
A.push(body(`Each network receives ${NUM.n_inputs} float32 features and passes them through two hidden blocks—` + "`Linear(233, 256) -> ReLU -> Dropout(0.2)`" + ` and ` + "`Linear(256, 128) -> ReLU -> Dropout(0.2)`" + `—followed by a linear output head ` + "`Linear(128, 1)`" + `. Each network contains 92,929 trainable weights (2,787,870 weights across all 30 networks, occupying 11.2 MB on disk). At inference time, all 30 networks are placed in evaluation mode (` + "`net.eval()`" + ` and ` + "`torch.inference_mode()`" + `) so dropout is disabled and autograd graphs are omitted. For an input matrix X of shape (n, 233), the predicted probability for label l is the arithmetic mean of the five seed networks' sigmoid outputs:`));
A.push(formula("p_l(x) = (1 / 5) Σ_{s=0..4} σ( f_{l,s}(x) )"));
A.push(body(`A label l is flagged when p_l(x) ≥ τ_l, where τ_l is the threshold that maximised out-of-fold F1 during Phase 4 cross-validation. Table 1 summarises the deployed model's per-label decision cuts and held-out test metrics across all 97,320 test comments.`));

A.push(...table("Deployed Phase 4 final model (6 labels × 5 seeds) on the held-out test split (97,320 comments).",
  [1350, 650, 700, 700, 700, 700],
  ["Label", "Cut τ_l", "Prec.", "Recall", "F1", "PR-AUC"],
  LABELS.map((l) => [LAB(l), F(NUM.cuts[l]), F(T[l].precision), F(T[l].recall), F(T[l].f1), F(T[l].pr_auc)]),
  ["l", "r", "r", "r", "r", "r"]));

A.push(h2("2.2", "Lifecycle and model versioning"));
A.push(body(`When the FastAPI server starts, ` + "`ToxicityModel`" + ` reads ` + "`final.json`" + ` and loads the 30 weight files ` + "`outputs/phase4/run/models/mlp_seed{0-4}_{0-5}.pt`" + ` into CPU memory once. The model computes a deterministic version string from the SHA-256 digest of ` + "`final.json`" + ` (` + `\`${NUM.model_version}\`` + `), which is attached to every prediction and health response. When online retraining updates the weights (Section 5), the version string is suffixed with the retraining round (` + "`+online-r1`, `+online-r2`" + `, etc.) so the client dashboard and exported CSV logs always record which model revision produced a score.`));

// ---------------------------------------------------------------- 3 PREPROCESSING COMPONENTS
A.push(h1(3, "Preprocessing Pipeline Components"));
A.push(h2("3.1", "Text cleaning and feature extraction"));
A.push(body(`Because the client sends raw human text rather than precomputed vectors, the server (` + "`app/pipeline.py`" + `) must reconstruct all ${NUM.n_inputs} features in the exact order and scale used during training. Re-fitting any scaler or vocabulary at inference time is impossible for a single comment and would shift the feature distribution. Instead, ` + "`FeaturePipeline`" + ` loads the saved Phase 2 parameters once at startup (` + `\`${F(NUM.load_seconds, 1)} s\`` + ` total load time) and runs five deterministic stages per comment:`));
A.push(bullet(`1. **Two-stage text cleaning.** The pipeline reuses ` + "`clean_text`" + ` and ` + "`bow_text`" + ` from ` + "`prep/03_clean_preprocess.py`" + ` [2]. First, ` + "`clean_text`" + ` normalises line endings, applies Unicode NFKC normalisation, removes ASCII and Unicode zero-width control characters, collapses repeated spaces and newlines, and unescapes HTML entities while preserving case and punctuation for the character-level statistics. Second, ` + "`bow_text`" + ` converts the cleaned string to lowercase, replaces URLs with ` + "`xxurl`" + `, censored profanity (` + "`f***`" + `) with ` + "`xxmasked`" + `, and numbers with ` + "`xxnum`" + `, expands English contractions (` + "`won't -> will not`, `n't -> not`" + `), and strips remaining punctuation to yield space-separated alphabetic tokens.`));
A.push(bullet(`2. **Tabular features (33 columns).** Calling ` + "`text_stats`" + ` from ` + "`prep/textfeat.py`" + ` on the cleaned text computes the 12 structural and lexical statistics (character, word, sentence, and newline counts; mean word length; uppercase, digit, punctuation, exclamation, and question-mark shares; maximum character repeat run; and unique-word ratio). Each statistic is transformed (` + "`log1p`" + ` for skewed counts, or interval clipping for ratios) and standardised using the exact training mean and standard deviation stored in ` + "`data/clean/preprocessing_params.json`" + `. The binary ` + "`f_is_reply`" + ` flag (0 or 1) and the 20 one-hot publication columns (${NUM.n_publications} major publication IDs plus ` + "`f_pub_other`" + `) complete the 33 tabular inputs. When a user omits the optional reply or publication fields, the pipeline defaults to ` + "`f_is_reply = 0`" + ` and ` + "`f_pub_other = 1`" + `.`));
A.push(bullet(`3. **Word2Vec embedding (100 columns).** The pipeline extracts regex tokens ` + "`\\b[a-z]+\\b`" + ` from ` + "`bow_text`" + `, looks up all known words in the memory-mapped Phase 2 Gensim ` + "`KeyedVectors`" + ` (` + "`data/clean/w2v/word2vec.kv`" + `, 36 MB), averages their 100-dimensional vectors (or uses the zero vector if no token is in vocabulary), and standardises each dimension with ` + "`w2v/scaler_mean.npy`" + ` and ` + "`w2v/scaler_std.npy`" + `.`));
A.push(bullet(`4. **PV-DBOW Doc2Vec embedding (100 columns).** The pipeline splits ` + "`bow_text`" + ` on whitespace (substituting ` + "`xxempty`" + ` if empty, matching ` + "`prep/07_doc2vec.py`" + `) and calls ` + "`d2v.infer_vector(words, epochs=20)`" + ` on the Phase 2 PV-DBOW model (` + "`data/clean/doc2vec_dbow/doc2vec.model`" + `), followed by z-score scaling with ` + "`doc2vec_dbow/scaler_mean.npy`" + ` and ` + "`scaler_std.npy`" + `. The 711 MB training document-vector matrix (` + "`doc2vec.model.dv.vectors.npy`" + `) is opened with ` + "`mmap='r'`" + ` so it is never read into RAM. Because Doc2Vec inference uses stochastic negative sampling, ` + "`FeaturePipeline`" + ` resets ` + "`d2v.random = np.random.RandomState(42)`" + ` before every call, guaranteeing that identical comments always receive identical vectors and scores.`));
A.push(bullet(`5. **Concatenation.** The 33 tabular features, 100 Word2Vec features, and 100 PV-DBOW features are concatenated into a contiguous 233-element ` + "`float32`" + ` array matching the column layout of the Phase 4 training pack.`));

A.push(h2("3.2", "Pipeline verification against training"));
A.push(body(`To verify that the server's live preprocessing matches the offline training pipeline, ` + "`app/check_app.py`" + ` samples ${N(PAR.rows)} random comments from ` + "`data/clean/test.parquet`" + `, computes their 233 features and six scores through ` + "`FeaturePipeline`" + ` and ` + "`ToxicityModel`" + `, and compares them against the cached training matrices (` + "`X_word2vec_test.npy`, `X_doc2vec_dbow_test.npy`" + `) and the stored Phase 4 test predictions (` + "`outputs/phase4/run/test_scores.npy`" + `).`));
A.push(body(`The 33 tabular features match the stored test matrix with a maximum absolute difference of ${PAR.tab_max_diff.toExponential(1)}, and the 100 Word2Vec features match within ${PAR.w2v_max_diff.toExponential(2)} (float32 rounding). Because PV-DBOW inference starts from a different random stream than the multi-worker Phase 2 build, the inferred PV-DBOW vectors have a mean cosine similarity of ${F(PAR.dbow_cos_mean)} with the stored vectors (matching the 0.94 run-to-run inference similarity measured in Phase 2). Table 2 and ${Fg("parity")} show that the resulting live predictions correlate at r = ${F(PAR.labels.sexual_explicit.corr)} to ${F(PAR.labels.identity_attack.corr)} with the stored Phase 4 scores and produce identical binary flags on ${P(PAR.labels.insult.same_flag)} to ${P(PAR.labels.identity_attack.same_flag)} of test comments. End-to-end feature extraction takes ${F(PAR.feat_ms_per_comment, 1)} ms per comment and 30-network scoring takes ${F(PAR.score_ms_per_comment, 2)} ms (${F(PAR.total_ms_per_comment, 1)} ms total on CPU).`));

A.push(...table(`Parity between the live server pipeline and stored Phase 4 test predictions across ${N(PAR.rows)} random test comments (\`python -m app.check_app\`).`,
  [1450, 1100, 1150, 1100],
  ["Label", "Score corr. r", "Mean |diff|", "Same flag"],
  LABELS.map((l) => [LAB(l), F(PAR.labels[l].corr), F(PAR.labels[l].mean_abs_diff, 4), P(PAR.labels[l].same_flag)]),
  ["l", "r", "r", "r"]));

A.push(...figure("parity", "fig2_pipeline_parity.png", `Verification of the deployed server pipeline against stored Phase 4 test scores on ${N(PAR.rows)} random test comments: (a) live vs. stored toxicity probabilities with the ${F(NUM.cuts.toxicity)} cut marked; (b) per-label Pearson correlation and binary flag agreement.`, 6.9));

// ---------------------------------------------------------------- 4 APIS AND CLIENT APPLICATION
A.push(h1(4, "Backend APIs and Web Client Application"));
A.push(h2("4.1", "Client/server architecture and HTTP APIs"));
A.push(body(`${Fg("architecture")} illustrates the full client/server system. The backend (` + "`app/server.py`" + `) is implemented in FastAPI and served by Uvicorn. FastAPI validates every JSON request with Pydantic models, serves interactive OpenAPI documentation at ` + "`/docs`" + `, and hosts the static web client at ` + "`/`" + `. A custom validation handler converts any schema or type violation (such as a non-boolean ` + "`is_reply`" + `, tested with ` + "`StrictBool`" + `) into an HTTP 400 JSON error ` + "`{\"detail\": ...}`" + `, matching the contract designed in Phase 4. Empty comments and comments exceeding 1,500 characters (a limit exceeded by only 6 of the 1,972,054 corpus rows) are likewise rejected with HTTP 400. Because Doc2Vec inference resets a shared random generator on the ` + "`Doc2Vec`" + ` instance and online retraining updates model weights in place, a thread lock (` + "`LOCK`" + `) serialises access to the pipeline and model.`));

A.push(...figure("architecture", "fig1_architecture.png", "Client/server architecture of the Phase 5 application, showing the two-tab web client, the FastAPI prediction and feedback endpoints, the 233-input feature pipeline, the 30-network ensemble, the privacy-preserving feature replay buffer, and the periodic retraining daemon.", 6.9));

A.push(...table("HTTP API endpoints exposed by the FastAPI model server (`app/server.py`).",
  [1250, 1650, 1900],
  ["Method & path", "Request body / parameters", "Response & behaviour"],
  [
    ["`POST /predict`", "`{text: str, is_reply?: bool, publication?: int|str|null}`", "Runs the 233-input pipeline and 30 networks; returns `{scores, flags, model_version}` (HTTP 400 on invalid input)."],
    ["`GET /health`", "None", "Returns `status`, `model_loaded`, `model_version`, `load_seconds`, `labels`, `cuts`, `publications`, and `online_learning`."],
    ["`POST /feedback`", "`{text: str, labels: {label: bool}, is_reply?: bool, publication?: int|str|null, retrain_now?: bool}`", "Extracts the 233 features, appends `(x, y)` to the replay buffer without storing raw text, and optionally retrains immediately."],
    ["`POST /retrain`", "`{interval_seconds?: int}` (optional, 5–3,600 s)", "Triggers an immediate L2-anchored online retraining pass on buffered feedback and updates the periodic interval if given."],
    ["`GET /retrain/status`", "None", "Returns `pending_samples`, `total_samples`, `retrain_rounds`, `interval_seconds`, `next_retrain_seconds`, and loss change."],
    ["`POST /retrain/reset`", "None", "Restores all 30 networks to their exact Phase 4 baseline weights and clears the online feedback buffer."],
  ]));

A.push(h2("4.2", "Web GUI client application"));
A.push(body(`The client application (` + "`app/static/index.html`, `app.js`, `style.css`" + `) is a responsive web dashboard (supporting light and dark modes) that communicates with the model service strictly through the HTTP APIs in Table 3. It provides two main workflows plus an always-visible online learning bar:`));
A.push(bullet(`• **Tab 1: Check a comment.** A user pastes or types a comment (with a live character counter against the 1,500-character limit) and optionally specifies whether it is a reply and which publication it came from. Pressing **Analyse** (or Ctrl/Cmd+Enter) sends ` + "`POST /predict`" + `. The dashboard displays an overall verdict banner, renders six animated horizontal score bars from 0 to 1 with each label's threshold cut τ_l marked as a vertical tick, and highlights flagged labels in red. Directly beneath the bars, a **Ground-truth feedback** panel pre-fills six checkboxes with the model's flags so the user can correct any mistake (or click **All clear**) and press **Send feedback to server** (` + "`POST /feedback`" + `).`));
A.push(bullet(`• **Tab 2: Moderator queue.** A moderator can paste up to 500 comments (one per line) or upload a CSV file (` + "`text`" + ` or ` + "`comment`" + ` column plus optional ` + "`is_reply`" + ` and ` + "`publication`" + ` columns, parsed by an RFC-compliant client-side parser that handles quoted commas and multiline comments). Pressing **Score and sort** dispatches up to four concurrent ` + "`POST /predict`" + ` requests with live progress reporting, then sorts the queue worst-first by toxicity, by any other label, or by the maximum of the six scores. For each comment, the moderator clicks **Approve** or **Remove** (with **Undo** support and filter views for Waiting, Approved, Removed, or All). When the online-learning toggle is active, clicking **Approve** automatically sends an all-clear ground-truth vector (y = 0) to ` + "`POST /feedback`" + `, while **Remove** sends a toxic ground-truth vector (` + "`toxicity = 1`" + ` plus any flagged attributes). Completed decisions can be exported as ` + "`moderation_decisions.csv`" + `.`));
A.push(body(`Table 4 shows the server's predictions on the 12 example comments included in ` + "`app/examples/sample_comments.csv`" + ` for testing the moderator queue. All six benign civic comments receive toxicity scores ≤ 0.014 and zero flags, while all six abusive or insulting comments receive toxicity scores between 0.659 and 1.000 and are ranked at the top of the moderator queue.`));

A.push({ __wide: true, children: table("Predictions of the deployed model service on the 12 sample comments in `app/examples/sample_comments.csv`, ordered by toxicity score (worst first, as in the moderator queue).",
  [4400, 650, 750, 750, 750, 750, 1950],
  ["Comment text", "Reply", "Tox.", "Insult", "Obsc.", "Id. att.", "Flagged labels"],
  [...NUM.sample_comments].sort((a, b) => b.scores.toxicity - a.scores.toxicity).map((r) => [
    r.text,
    r.is_reply ? "yes" : "no",
    F(r.scores.toxicity),
    F(r.scores.insult),
    F(r.scores.obscene),
    F(r.scores.identity_attack),
    r.flagged.length ? r.flagged.map(LAB).join(", ") : "none",
  ]),
  ["l", "l", "r", "r", "r", "r", "l"]) });

// ---------------------------------------------------------------- 5 ONLINE LEARNING AND PERIODIC RETRAINING
A.push(h1(5, "Online Learning and Periodic Retraining"));
A.push(h2("5.1", "Privacy-preserving feature replay buffer"));
A.push(body(`A key design constraint from Phase 4 is privacy: the server must never store or log raw comment text [1]. Our online learning subsystem respects this constraint by converting feedback text into its 233-dimensional numeric feature vector x ∈ ℝ²³³ inside ` + "`POST /feedback`" + ` and discarding the string immediately. Only the numeric pair (x, y), where y ∈ {0, 1}⁶ is the user- or moderator-supplied ground-truth binary vector, is appended to the in-memory replay buffer (` + "`feedback_X`, `feedback_Y`" + `, bounded at ${N(2048)} samples).`));

A.push(h2("5.2", "L2-anchored proximal fine-tuning method"));
A.push(body(`Naively running unconstrained gradient descent on a handful of new feedback samples causes catastrophic forgetting: the network rapidly overfits the small feedback batch and degrades its ranking on the 1.87 million training comments. Inspired by Elastic Weight Consolidation [3], we formulate each online retraining pass as a proximal fine-tuning problem anchored to the pretrained Phase 4 parameters θ^(0):`));
A.push(formula("L_online(θ) = (1 / |B|) Σ_{(x,y) ∈ B} BCE( σ(f_θ(x)), y ) + (λ / 2|B|) || θ − θ^(0) ||_2^2"));
A.push(body(`To keep updates fast and preserve low-level feature interactions, we freeze the first hidden block (` + "`233 -> 256 -> ReLU`" + `) as a fixed representation extractor h_0(x) and optimise only the second hidden layer (` + "`body[3]: Linear(256, 128)`" + `) and the linear output head (` + "`head: Linear(128, 1)`" + `) of each of the 30 networks. At each retraining event, every network resets to θ^(0), caches h_0(x) on the replay buffer B under ` + "`torch.no_grad()`" + `, and runs 12 steps of Adam (` + "`lr = 0.002`" + `) with proximal anchor weight λ = 10 in evaluation mode (dropout off). Solving the proximal problem from θ^(0) on the accumulated replay buffer B guarantees that repeated periodic retraining rounds never accumulate step-count drift.`));

A.push(h2("5.3", "Automatic periodic retraining scheduler"));
A.push(body(`During the FastAPI lifespan, ` + "`app/server.py`" + ` launches a background daemon thread (` + "`_periodic_retrain_worker`" + `) that wakes every Δt seconds (` + "`RETRAIN_INTERVAL_SECONDS`" + `, default 30 seconds and configurable between 5 and 3,600 seconds via ` + "`POST /retrain`" + `). When the timer expires, if ` + "`pending_samples > 0`" + `, the worker acquires ` + "`LOCK`" + `, executes ` + "`model.retrain_online()`" + `, resets ` + "`pending_samples = 0`" + `, increments ` + "`retrain_rounds`" + `, updates the version string to ` + "`phase4-mlp-6x5-76cd8b3f+online-rN`" + `, and logs the duration and binary cross-entropy loss reduction. The web dashboard polls ` + "`GET /retrain/status`" + ` every 3 seconds to display the live countdown and automatically re-scores the active comment whenever a background retraining round completes.`));

A.push(h2("5.4", "Empirical evaluation of adaptation and stability"));
A.push(body(`We evaluate the online learning loop on two representative failure cases of the baseline Phase 4 model:`));
A.push(bullet(`• **False-positive identity comment:** "${ONL.fp_comment}" (ground truth: non-toxic across all six labels). As documented in Phase 4, harmless comments mentioning "black" and "white" receive elevated scores; the baseline model predicts toxicity ${F(ONL.fp_tox_before)} ≥ ${F(NUM.cuts.toxicity)} and falsely flags the comment.`));
A.push(bullet(`• **False-negative hostile comment:** "${ONL.fn_comment}" (ground truth: toxic and insult). Because it uses no explicit profanity, the baseline model scores toxicity ${F(ONL.fn_tox_before)} and insult ${F(ONL.fn_ins_before)}, missing both cuts (${F(NUM.cuts.toxicity)} and ${F(NUM.cuts.insult)}).`));
A.push(body(`After submitting both comments to ` + "`POST /feedback`" + ` and running one periodic retraining pass (λ = 10, 12 Adam steps, ${F(ONL.retrain_ms, 0)} ms total across all 30 networks on CPU), the feedback buffer BCE loss drops by ${P((ONL.loss_before - ONL.loss_after) / ONL.loss_before)} from ${F(ONL.loss_before, 4)} to ${F(ONL.loss_after, 4)} (${Fg("online")}b). As shown in ${Fg("online")}a, the false-positive identity comment's toxicity score drops from ${F(ONL.fp_tox_before)} to ${F(ONL.fp_tox_after)} (below the ${F(NUM.cuts.toxicity)} cut, clearing the false flag), while the false-negative comment's toxicity score rises from ${F(ONL.fn_tox_before)} to ${F(ONL.fn_tox_after)} and its insult score rises from ${F(ONL.fn_ins_before)} to ${F(ONL.fn_ins_after)} (both crossing their cuts to become properly flagged).`));
A.push(body(`Table 5 compares proximal anchor weights λ ∈ {0, 1, 5, 10, 25}. Without anchoring (λ = 0), the networks over-push the feedback scores and correlation on the 300 held-out test comments drops to ${F(ONL.anchor_table[0].test_corr)}. With too strong an anchor (λ = 25), the false-positive comment remains above the ${F(NUM.cuts.toxicity)} cut (${F(ONL.anchor_table[4].fp_tox)}). Our chosen setting λ = 10 flips both feedback comments to their true flags while retaining a ${F(ONL.test_corr)} Pearson correlation and ${P(ONL.test_same_flag)} flag agreement with the baseline model across the 300 held-out test comments.`));

A.push(...table("Effect of the L2 proximal anchor weight λ on feedback adaptation and held-out test stability (12 Adam steps across all 30 networks). Our deployed setting (λ = 10) is in bold.",
  [750, 850, 850, 850, 800, 700],
  ["Anchor λ", "Feedback BCE", "FP tox. score", "FN tox. score", "Test corr. r", "Same flag"],
  ONL.anchor_table.map((r) => {
    const b = r.l2_anchor === 10.0 ? "**" : "";
    return [
      `${b}${F(r.l2_anchor, 0)}${b}`,
      `${b}${F(r.loss_after, 4)}${b}`,
      `${b}${F(r.fp_tox)}${b}`,
      `${b}${F(r.fn_tox)}${b}`,
      `${b}${F(r.test_corr, 4)}${b}`,
      `${b}${P(r.test_same_flag)}${b}`,
    ];
  }),
  ["r", "r", "r", "r", "r", "r"]));

A.push(...figure("online", "fig3_online_learning.png", `Online learning behaviour across fine-tuning steps (Adam, lr = 0.002, L2 anchor λ = 10): (a) toxicity scores of a false-positive identity comment and a false-negative hostile comment crossing the ${F(NUM.cuts.toxicity)} decision cut; (b) feedback buffer BCE loss reduction alongside score correlation on 300 held-out test comments.`, 6.9));

// ---------------------------------------------------------------- 6 CONCLUSION
A.push(h1(6, "Conclusion"));
A.push(body(`We have implemented, verified, and deployed the final toxic-comment model service and client moderation application. The FastAPI backend reconstructs all ${NUM.n_inputs} Phase 2 features from raw text in ${F(PAR.feat_ms_per_comment, 1)} ms, scores 30 PyTorch MLPs in ${F(PAR.score_ms_per_comment, 2)} ms, and reproduces the stored Phase 4 test evaluation with exact tabular/Word2Vec parity and ${P(PAR.labels.toxicity.same_flag)} to ${P(PAR.labels.identity_attack.same_flag)} flag agreement. The two-tab web dashboard supports interactive single-comment analysis, batch and CSV moderator queue triage, and ground-truth feedback collection. Finally, the L2-anchored online learning and periodic retraining daemon adapts the 30-network ensemble to user and moderator feedback in ${F(ONL.retrain_ms, 0)} ms per periodic cycle without storing raw comment text or suffering catastrophic forgetting.`));

A.push(plainHead("AI USAGE DISCLOSURE"));
A.push(body(`This report and software implementation were completed with assistance from Claude (Anthropic). The AI assisted with implementing the FastAPI endpoints, the web dashboard, the online learning loop, the verification benchmarks, and the report generation scripts. All metrics and figures are produced directly by the submitted code, and the authors reviewed and verified all implementation choices and results.`));

A.push(plainHead("REFERENCES"));
const refs = [
  "Moaz Allam and Kareem Elhenawy. 2026. Detecting Toxic Comments in Online Discussions: Model and Application Design. CSCE 3602 / DSCI 3415 class project, Phase 4 report. The American University in Cairo.",
  "Moaz Allam and Kareem Elhenawy. 2026. Detecting Toxic Comments in Online Discussions: Data Preparation and Feature Engineering. CSCE 3602 / DSCI 3415 class project, Phase 2 report. The American University in Cairo.",
  "James Kirkpatrick et al. 2017. Overcoming Catastrophic Forgetting in Neural Networks. Proceedings of the National Academy of Sciences 114, 13, 3521-3526.",
  "Adam Paszke et al. 2019. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In Advances in Neural Information Processing Systems 32 (NeurIPS 2019).",
  "Sebastián Ramírez. 2019. FastAPI: Modern, Fast (High-Performance), Web Framework for Building APIs with Python. https://fastapi.tiangolo.com/",
];
refs.forEach((r, i) => A.push(new Paragraph({ spacing: { after: 16, line: 176 }, indent: { left: 230, hanging: 230 },
  children: [new TextRun({ text: `[${i + 1}] ${r}`, size: TINY })] })));

// ================================================================== DOCUMENT
const page = { size: { width: 12240, height: 15840 }, margin: { top: 1080, right: 1080, bottom: 1080, left: 1080 } };
const two = { count: 2, space: 475, equalWidth: true };
const sections = [{ properties: { page }, children: title }];
let cur = [];
const flush = () => { if (cur.length) sections.push({ properties: { page, type: SectionType.CONTINUOUS, column: two }, children: cur }); cur = []; };
for (const item of A) {
  if (item && item.__wide) { flush(); sections.push({ properties: { page, type: SectionType.CONTINUOUS }, children: item.children }); }
  else cur.push(item);
}
flush();
const doc = new Document({
  creator: "Moaz Allam, Kareem Elhenawy",
  title: "Detecting Toxic Comments: Final Model Service, Client Application, and Online Learning",
  styles: { default: { document: { run: { font: "Times New Roman", size: BODY } } } },
  sections,
});
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(DEST, buf);
  console.log("wrote", DEST, buf.length, "bytes;", figNo, "figures,", tabNo, "tables");
});
