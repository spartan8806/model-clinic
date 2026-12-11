# Changelog

All notable changes to model-clinic are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Added

- **Fork / edit thinking from the live trace page.** The token inspector on
  `/trace` now offers the same actions as the chat page: Fork here, Force an
  alternative token, and Ban token + fork before it. The continuation is
  re-streamed from the kept token-id prefix (ephemerally server-side, so the
  stored trace capture is not overwritten) and re-indexed after the kept
  tokens. The chat fork re-indexes its continuation the same way and is
  ephemeral for the same reason.
- **Close thinking + fork.** Thinking-token inspectors on `/trace` and
  `/chat` gain a "Close thinking + fork here" button: it inserts this
  model's end-of-thinking marker (inferred from the prefix text, e.g.
  `</think>`) after the selected token and continues as the answer — the
  fix for a run that derives its result but burns the budget re-verifying.
  MCP `fork_thought(close_thinking=True)` does the same server-side, and
  the graph thought editor gains a "Close thinking at step" button that
  fills its inject box with the marker for the current step.
- **Insert your own words mid-thinking.** The same inspectors gain a text
  box + "Fork with this text inserted": the text is tokenized as the fork
  suffix at the selected token (the stream-injection edit), for premise
  repairs that force/ban cannot express. MCP parity is the existing
  `fork_thought(suffix=...)` parameter.
- **Activation steering (§11.4 lever) on the transformers stream.** Set
  `steering_path` (a `.pt` file holding one vector, one per chosen layer,
  or a `{layer: vector}` dict), `steering_layers`, and
  `steering_strength`: forward hooks add `strength × vector` to the chosen
  decoder layers' outputs during generation, validated before the first
  token and always removed afterwards (even on error/early close). The
  llama.cpp backend refuses steering honestly (no hidden-state access).
  Strength 0 is bit-identical to unsteered; the stream meta reports the
  layers/strength, never the path. MCP `run_trace`/`run_chat`/
  `fork_thought` accept the same three settings (validated client-side,
  omitted from requests when no steering path is given), and the Live
  Trace page gains steering vector/layers/strength controls (transformers
  only, persisted with the form; forks inherit the current settings), and
  the Chat page gains the same controls with the same validation,
  persistence, and fork inheritance.
- **Steering-vector builder (`model-clinic steer-build`).** Builds a
  steering `.pt` file from contrastive prompt pairs (`--pos`/`--neg` or
  `--pairs-file`): captures each chosen decoder layer's last-token hidden
  state for positive vs negative prompts via the same hooks the consumer
  steers with, and saves `mean(pos) − mean(neg)` per layer
  (`{str(layer): vector}`, unit-normalized unless `--no-normalize`).
  `--layers` picks absolute decoder layers (default: last), `--chat` wraps
  prompts in the chat template, and output is written atomically,
  refusing to overwrite without `--force`.
- **Steering-strength sweep (`model-clinic steer-sweep`).** Tries a
  steering vector at many strengths (`--strengths`, default −2…4) on one
  prompt, scoring each run by mean token entropy and distinct-token
  ratio through the same `hf_stream` path the live trace uses, then
  recommends the gentlest strength with the lowest entropy among
  non-collapsed (distinct ≥ 0.5) rows — or reports honestly that none
  qualifies. Greedy by default for determinism; `--json` writes the
  full table, `--layers`/`--max-tokens`/`--temperature`/`--seed` mirror
  the stream settings.
- **Entropy-spike anomaly stop (detect step, §11.1).** Optional
  `anomaly_factor` (1–1000) halts a transformers stream when a token's
  exact entropy exceeds the factor × median entropy of the previous 16
  tokens (after a 16-token warmup): the token is flagged, an `anomaly`
  record is emitted, and the run ends with stop=`anomaly`. The llama.cpp
  backend refuses it (top-k lower-bound entropy only). MCP live-trace
  tools accept and surface it, and the Live Trace page gains an
  "Anomaly stop factor" control with a red-outlined flagged token and a
  status callout naming entropy vs baseline. With `anomaly_pause` on,
  the stream pauses at the anomaly instead of stopping: the Live Trace
  page shows a Resume button that releases the generator via
  `POST /api/stream/resume` (per-run `stream_id`; stopping while paused
  releases it first), and generation continues from the flagged token.
  Chat and graph pages carry the same factor control in stop mode (no
  pause there); on the graph page the flagged fork token is ringed on
  the canvas and outlined in the trace strip.
- **Repetition-loop stop (pattern watcher).** Optional `loop_ngram`
  (1–16) + `loop_repeats` (2–20, default 3; setting either activates
  with the other's default) halts a transformers stream when the last
  generated tokens are the same n-gram repeated consecutively: the
  token is flagged `loop`, a `loop` record names the pattern, and the
  run ends with stop=`loop`. Anomaly takes precedence on a shared
  token. The llama.cpp backend refuses it (token-level pattern access).
- **Fork prefixes are validated, not silently shortened.** Chat, graph
  trace, and MCP forks previously dropped kept tokens lacking integer ids,
  which misaligns ids against prefix text. They now refuse with an error.
  MCP `fork_thought` also includes the forced token's own text in
  `prefix_text` (recovered from the trace) so phase tracking sees it.

### Changed

- **No-op treatments no longer count as applied.** Advisory prescriptions
  and already-healthy spectral checks reported success without changing any
  tensor; they inflated the applied count and could trigger a vacuous
  `--save`. `TreatmentResult.changed` now records whether the tensor
  actually differs from its backup, `treat` prints `NO-OP` for them, and
  only real changes count toward applied/save/validation.
- **`diagnose()` performance.** Detectors and collectors now share per-tensor
  statistics through a `_cached_stat` memo in the diagnose context (per-element
  norm in both expression variants, float mean), so identical full-tensor
  reductions run once per tensor instead of once per detector. `detect_all`
  also hoists its tensor-eligibility filter out of the per-detector loop.
  Findings are unchanged; `diagnose()` on a synthetic 194M-parameter
  checkpoint dropped from ~54-64s to ~44-47s (full suite: 863 passed,
  3 skipped).
- **CI single-exam optimization.** The GitHub Action runs `exam` once and
  reuses the score for the threshold gate and the `health-score` output.
- **HF trace.** The live trace computes logits only for the final position
  (`logits_to_keep=1`) in a single forward pass, with no extra forward step.

### Fixed

- **`mcp` extra capped below 2.** mcp 2.x renamed `FastMCP`, breaking
  `mcp_server` import on a fresh install of the unbounded `mcp>=1.0` spec.
- **MCP introspect fork wrapper passes `close_thinking`.** The ephemeral
  wrapper used in introspect mode lacked the new parameter, so
  `fork_thought(close_thinking=True)` errored there.
- **Static rollback covers a failed before-test.** When `treat --test`
  could not measure the before state but measured the after state, neither
  rollback gate ran and a regressed treatment could be saved. The static
  health gate now also applies when there is no measured baseline.
- **`activation-repair` validates before saving.** It re-audits the repaired
  model and rolls back (saving nothing) when the destructive-layer count
  grows; it also no longer saves an unchanged checkpoint when no layer
  matched the repair. `--no-rollback` overrides, mirroring `treat`.
- **Graft never merges across shapes.** Same-key tensors with different
  shapes/dtypes (different architectures) previously competed on score and
  the winner's shape landed in the merged checkpoint. Only tensors matching
  the first checkpoint's shape/dtype per key can compete now; module-level
  grafting requires a whole matching group or falls back per-key. Skips are
  counted as `shape_mismatched_skipped` in the manifest summary.
- **Distillation repair always restores freeze state.** If training raised,
  dead-module parameters stayed frozen and everything else stayed frozen
  too; the old cleanup also un-froze parameters the caller had deliberately
  frozen. `distill_repair` now restores the caller's `requires_grad` flags
  in a `finally`, stays in eval mode to match teacher capture, and restores
  the freshly-reset weights if training diverges to a non-finite loss
  instead of returning NaNs.
- **Spectral rank selection is device-safe; SVD failures are reported.**
  Effective-rank computation no longer mixes a CPU scalar tensor into
  `searchsorted` over possibly-CUDA singular values, and a failed SVD
  (e.g. a NaN tensor) is reported as such instead of "already
  well-conditioned". The no-op `changed` comparison is also NaN-aware
  (`torch.equal` marks any NaN-containing tensor as changed).
- **`activation_cmd.main()` dispatch is robust.** It previously sniffed
  `sys.argv[0]` for "repair", which only worked via cli.py's argv rewrite;
  a direct call with the subcommand in argv[1] ran the audit (or fed the
  subcommand to argparse as the model path). Both forms now dispatch and
  strip correctly.
- **Calibration loading validates its inputs.** Negative token ids in `.pt`
  calibration files now raise instead of crashing later in an embedding
  lookup, empty samples are skipped (they would reach the model as
  zero-length sequences), and malformed `.jsonl` lines report
  `path:lineno` instead of a raw JSONDecodeError/AttributeError.
- **`spectral --save` works; save counts are truthful.**
  `spectral_cmd` called `save_state_dict(state_dict, args.save)` — missing
  the output-path argument, so `--repair --save` crashed with TypeError
  whenever anything was denoised. And `save_state_dict`'s return value
  counted every tensor in the dict on most paths, not tensors actually
  changed; it now counts only tensors differing from the original
  (NaN-aware), and refuses to overwrite the source checkpoint in place.
- **MCP `treat_checkpoint` rolls back on regression.** It applied treatments
  and saved unconditionally, unlike CLI `treat`: a net health-score
  regression now rolls every applied treatment back, saves nothing, and
  reports `rolled_back`/`rollback_reason`. Its `applied_count` also counts
  only treatments that actually changed a tensor, and a run with no changes
  no longer writes a copy.
- **CLI validation errors exit cleanly.** `cli.main()` wraps dispatch so a
  `ValueError` (bad path, in-place overwrite refusal, invalid settings)
  prints `model-clinic: error: ...` and exits 1 instead of a traceback.
- **`model-diff` handles NaN tensors truthfully.** Identical NaN-containing
  tensors previously reported NaN distances and counted as changed (and
  poisoned sorting/module drift); they now detect exact NaN-aware equality
  and report frozen with zero distances. Changed/frozen counts are tallied
  during the scan (the old derived count broke under `--top`), NaN sort
  keys go last instead of destabilizing order, and `--export` writes strict
  JSON (non-finite values become strings, `allow_nan=False`).
- **`compare` no longer misses NaN-involving changes.** A NaN→finite (or
  finite→NaN) edit computed a NaN delta norm and counted as unmodified;
  such changes are now detected by exact NaN-aware equality, reported with
  an infinite-delta sentinel, excluded from the average delta, and emitted
  as strict JSON in both `--json` and `--export`.
- **`diagnose()` handles sparse tensors.** Sparse weights crashed
  detectors (`norm_sparse` with a dim argument); diagnose now analyzes
  their dense equivalents without mutating the caller's dict, and
  `apply_treatment` refuses sparse tensors with a clear message instead of
  failing opaquely mid-mutation.
- **MRI tool/report surface SVD failures honestly.** `_layer_to_dict`
  dropped the `svd_failed` flag and emitted `round(NaN)` JSON tokens; it
  now reports null metrics and exports strict JSON. The report heatmap
  clamps unknown utilization to grey "n/a (SVD failed)" instead of
  alarming red.
- **`xray` survives empty and NaN tensors.** `param_stats` crashed on
  zero-element tensors (`min()` on empty), and NaN stats poisoned sorting
  and produced invalid JSON exports. Empty tensors now report null stats
  and print as `(empty)`, NaN/None sort keys go last, and `--export` writes
  strict JSON.
- **Neurons/attention/logit-lens tools handle empty and non-finite input.**
  Empty activations crashed or produced NaN stats, NaN values won top-k/
  argsort rankings and leaked into exports, `top_k` larger than the
  vocabulary crashed, single-token attention misreported maximal focus as
  diffuse, and short-sequence recent-attention was a hardcoded 1.0. All now
  report nulls honestly, exclude non-finite values from rankings, measure
  instead of fabricating, and export strict JSON.
- **HTML report survives NaN/Inf checkpoints.** Histograms crashed on
  non-finite values (`int(NaN)`), norm bars emitted `width="nan"`, gauges
  showed NaN as a full 100, and category bars emitted `nan%`/`inf%` widths.
  Charts now sanitize non-finite scores/values at the data source (raw
  values remain in title text).
- **Synthetic presets now trigger what they claim.** `heavy-tails` fired
  only intermittently (its kurtosis sat exactly on the detector threshold;
  it now derives outlier density from `kurtosis_target`, default 3000), and
  `everything-broken`'s all-zero corruption zeroed an already-zero bias —
  it now zeroes a weight matrix. Preset→condition mapping is covered by
  tests for all presets.
- **Health score, badge, and GitHub Action hardening.** Unknown/NaN
  severities could score a broken model 90/A or 100; NaN/Inf scores crashed
  bars/grades/prints or rendered verbatim in badges; badge label/grade were
  unescaped (XML injection) and model-card fields allowed markdown
  injection; the Action gate failed OPEN on NaN scores (publishing
  `health_score=nan`) and tracebacked on missing env vars. Scores are now
  clamped/validated, strings escaped, and the gate fails closed.
- **Step page and model picker tolerate missing/NaN data.** Null tokens,
  missing layer/head/context fields, and non-finite metrics rendered
  `NaN%`/`Infinity` or crashed; empty candidate lists crashed `advance()`.
  Both pages now normalize payloads, clamp metres, and disable controls
  that cannot run.
- **Token graph and checkpoint editing validate inputs.** Negative token
  ids silently edited the last embedding row, bogus tables silently used
  output weights, non-finite rows broke strict JSON, malformed `#id`
  queries crashed cryptically, and the graph `show` path could emit
  `allow_nan` JSON. Ids/tables/limits/vectors are now validated before any
  mutation.
- **Integrations and HF callback survive broken optional deps.** A wandb/
  mlflow install raising non-ImportError, `log_every=0`, `findings=None`,
  or NaN health metrics could crash training; the HF callback crashed when
  the model was absent at train-begin and broke on transformers 5.x
  callback kwargs. Imports are broadly guarded, NaN metrics are dropped
  before logging, freeze/log state is defensive, and the monitor is created
  lazily when a model appears.
- **Profiles and references are mutation-proof.** Registry/profile/
  reference results are deep copies (caller mutation previously polluted
  singletons), names are case/whitespace-insensitive, unhashable or
  malformed definitions fail fast with clear errors instead of leaking
  TypeErrors or silently scoring wrong, and corrupted reference entries
  are skipped instead of KeyErroring.
- **Plugin loading is failure-isolated.** A crashing entry-point discovery
  or a plugin raising (including SystemExit) previously broke diagnose and
  blocked remaining plugins; partial registrations could overwrite built-in
  detectors. Discovery/loading now warn and continue, failed plugins roll
  back their registrations, duplicates are skipped, and plugin scaffolding
  validates names (no traversal), never truncates existing files, and
  cleans up only its own just-created tree on failure.
- **Model switching never leaves half-state.** A failed llama/HF switch
  previously released the working server or left phantom jobs/forwards;
  failed starts now stop everything they spawned and restore the previous
  model fields, malformed remote cache/catalog payloads degrade to
  filtered results, stale refresh results from a previous ssh host are
  dropped, and failed settings saves roll back in-memory state.
- **Autopsy and prune suggestions stop lying on non-finite input.**
  All-Inf tensors slipped through SVD as "prune 90%, low risk"
  (rank_utilization now null for non-finite input), rank-1 matrices were
  conflated with rank-0, sparse/meta tensors crashed helpers, severity
  ranking was lexicographic (WARN+INFO ranked as INFO), and JSON exports
  emitted bare NaN/Infinity. Counts now rank ERROR<WARN<INFO, zero-row
  pairs count as identical, and exports are strict JSON.
- **Ablation and embedding neighbors validate ids and vectors.** Negative
  layer indices silently wrapped, NaN neurons ranked first (torch sorts
  NaN first descending), negative `top_n` selected nearly everything,
  empty prompts crashed, failed ablations leaked hooks, OOB/negative/
  reversed embedding read spans wrapped or crashed, and NaN neighbor
  scores propagated to the UI. All entry points now validate before
  mutating and sanitize scores to finite values.
- **`report` can no longer destroy its input, dashboard port handling is
  honest.** `report ckpt.pt -o ckpt.pt` overwrote the checkpoint with HTML
  (output path now validated against input/dir/parent before loading);
  `--port 99999` tracebacked, `--port 0` advertised `localhost:0`, empty
  reports served blank 200s, and failed generations leaked temp files.
  Ports are range-validated, the bound port is advertised, errors are
  clean exits, and cleanup is guaranteed.
- **Model catalog scanning survives corrupt caches and hostile trees.**
  Malformed scan-cache/settings JSON, non-dict configs, oversized files,
  deep Ollama manifests, digest path traversal (`../../`), symlink loops,
  and huge directories could crash or hang the whole scan. Loading is now
  size-capped and shape-validated with per-entry/per-folder isolation.
- **Workspace HTTP errors no longer leak local paths.** Error responses
  returned raw exception text including filesystem paths and credentials;
  they are now sanitized (`<path>` redaction, strerror-only for OSError,
  internal errors generic 500s with server-side logs), auth failures
  return JSON 403, unknown routes 404, Content-Length parsing is strict,
  and unhashable `kind`/`revision` inputs fail cleanly instead of crashing.
- **Llama trace parsing survives malformed servers.** Non-dict `/props`,
  invalid `n_ctx`, unhashable model paths, non-dict tokenize/entry or
  completion payloads, and out-of-range byte pieces crashed connect/tokenize
  or poisoned caches; plain-text HTTP error bodies were discarded. Payloads
  are now validated before any state mutation (no partial prompt cache),
  error explanations never raise, thinking-level probing is bounded, and
  prompt-id handling rejects strings/dicts/bad ids cleanly.
- **`validate` verdicts are honest on empty/metadata/quantized tensors.**
  Empty, metadata-only, and TensorRT-metadata checkpoints could pass with
  "0 tensors"; quantized/meta tensors crashed integrity checks; size
  accounting undercounted complex/float8 dtypes. Uninspectable float
  tensors now FAIL as "could not check finiteness", and size uses
  `element_size()`. Validation verdicts also treat NaN PPL/health as
  no-evidence/inconclusive instead of silently improving, and emit
  strict-JSON-safe reports.
- **MRI placeholders are labelled, not plausible-looking.** Empty, 1-D,
  0-dim, and NaN/Inf layers crashed or produced 0.0-filled metrics
  indistinguishable from a real zero matrix, and failed layers dragged
  summary aggregates. SVD failures now return NaN metrics with
  `svd_failed` set, summaries exclude failed layers (`n_svd_failed`),
  and zero-matrix ratios no longer report `inf`.
- **Surgery ops validate before mutating.** Negative neuron/head indices
  silently wrapped or no-opped, head slices on indivisible shapes made
  rows unreachable, NaN/inf factors poisoned weights, inverted clamps
  silently set everything to max, non-float targets truncated or crashed
  opaquely, and unknown reset methods reported success doing nothing.
  All ops now reject bad indices/parameters/targets before touching
  weights, and interactive undo history records only successful ops.
- **README accuracy.** Documented the five previously-undocumented
  console scripts and corrected the Layer stepper context-cap claim (no
  192-token/80-pass caps exist; bounds come from the model's max position
  embeddings or the llama.cpp server), with tests tying README claims to
  CLI routing, scripts, and flags.
- **HF auto-detect validation gate.** Auto-detected Hugging Face models pass
  the same model-weights validation as checkpoint files on load and diagnose.
- **Zero-model-weight checkpoints rejected.** `diagnose()` and
  `load_state_dict()` raise when a checkpoint contains no model weights, so
  metadata-only tensors no longer produce a vacuous report.
- **GitHub Action inputs via env.** `action.yml` passes inputs through
  environment variables read by `_action.py` instead of interpolating them
  into bash.
- **Safetensors-format treatment export.** `treat --save <path>.safetensors`
  writes safetensors format, preserving source file metadata.
- **Unicode preserved across streamed token boundaries.** Streamed tokens use
  an incremental UTF-8 decoder (with decoder-context retention for Hugging
  Face streams) so characters split across tokens survive intact.
- **`autopsy` / `prune-suggest --json` status lines moved to stderr.** In JSON
  mode, loading/status lines go to stderr so stdout stays parseable JSON.

## [0.4.2] - 2026-05-26

### Added

**Treatment validation loop**

`treat` now reports what a treatment actually did, not just that it ran.

- New `ValidationReport` type and `print_validation_report()` (`_validation.py`),
  exported from the public API.
- Every `treat` now prints a before/after table with a verdict
  (`IMPROVED` / `REGRESSED` / `NEUTRAL` / `ROLLED BACK`).
- **Health-score delta is pure static analysis** — it runs on every checkpoint
  with no GPU, tokenizer, or `--test` required (re-diagnoses the treated state
  dict). PPL and coherence deltas are added automatically when `--test` is used.
- Self-protecting: static-only runs now auto-roll-back if a treatment *lowers*
  the health score; when `--test` is on, measured PPL/coherence regression keeps
  final say (runtime evidence outranks the static score).
- `--export` JSON now includes after-treatment PPL and coherence.

### Fixed

- `__version__` was stale at `0.3.0`; now tracks the package version.
- Validation output is ASCII-safe (falls back from unicode arrows / em-dashes on
  cp1252 consoles) so `treat` cannot crash on Windows terminals.

## [0.4.1] - 2026-03-16

### Changed

- **Threshold calibration.** Recalibrated detector thresholds against real
  Qwen2.5-0.5B-Instruct weights to eliminate false positives. The base model
  now scores 96/A (was 49/F under the old, over-sensitive thresholds).

## [0.4.0] - 2026-03-13

### Added

**Deep Repair System (Levels 2-5)**

The treatment pipeline now goes far beyond cosmetic fixes. Four new repair depths
operate on increasingly fundamental model properties.

**Level 2: Spectral Surgery** (`_repair/spectral.py`)
- `spectral_denoise(tensor, energy_threshold, max_condition, min_rank_ratio)` — SVD-based denoising that truncates noise-carrying singular values while preserving signal
- `spectral_analysis(tensor)` — read-only diagnostic: singular value spectrum, effective rank, condition number, energy distribution
- `SpectralReport` dataclass with before/after metrics
- Auto-triggers for `gradient_noise` findings with condition number > 10,000
- CLI: `model-clinic spectral <model_path> [--repair]`
- Real result: attention layer condition number 30,321 → 35; memory bank 1.4B → 1,000

**Level 3: Distillation Repair** (`_repair/distill.py`, `_repair/calibration.py`)
- `identify_dead_modules(findings)` — detects module subtrees with 2+ of {identical_rows, gradient_noise ERROR, model_aging}
- `reset_module_params(state_dict, prefix)` — Xavier uniform for 2D+, zeros for 1D biases
- `distill_repair(model, dead_modules, calibration_loader)` — freeze working layers as teacher, reset dead modules, train dead modules to match teacher activations
- `load_calibration_data(path)` — supports .jsonl, .txt, .pt formats
- `generate_random_calibration()` — fallback when no real data available
- Real result: 300M model 65/C → 71/C; weights category 65 → 80; 13 findings → 9

**Level 4: Cross-Checkpoint Grafting** (`_repair/graft.py`)
- `score_parameter(key, tensor)` — health score for a single parameter
- `graft(checkpoints)` — load multiple checkpoints, score each parameter version, pick the best
- `graft_modules(checkpoints, depth)` — same at module-group level
- `GraftManifest` with provenance tracking, JSON export, and summary report
- CLI: `model-clinic graft ckpt1.pt ckpt2.pt [-o merged.pt] [--manifest manifest.json]`

**Level 5: Activation-Guided Repair** (`_repair/activation.py`)
- `activation_audit(model, calibration_data)` — forward hooks on all layers, measures rank change, norm ratio, entropy change, cosine similarity per layer
- `find_destructive_layers(stats)` — flags layers that collapse rank (>30%), explode norms (>10x), or destroy entropy
- `activation_repair(model, destructive_layers, strategy)` — three strategies: shrink (scale params), passthrough (identity), interpolate (average neighbors)
- `LayerStats` and `ActivationReport` dataclasses
- CLI: `model-clinic activation-audit`, `model-clinic activation-repair`

**New CLI Commands** (7 new)
- `model-clinic spectral` — SVD spectrum analysis and repair
- `model-clinic graft` — cross-checkpoint merging
- `model-clinic activation-audit` — per-layer activation analysis
- `model-clinic activation-repair` — fix destructive layers

**Surgical Repair Script** (`scripts/surgical_repair.py`)
- End-to-end pipeline: L1 cosmetic → L2 spectral → L3 distillation
- Includes minimal RecurrentTransformer class for the ATLES 300M model
- Tested on RTX 3060: 62/D → 71/C in ~9 seconds

### Changed
- `gradient_noise` prescriber upgraded from advisory to `spectral_denoise` action for condition > 10K
- `gradient_noise` risk level raised from "low" to "medium"

### Stats
- 22 static detectors, 6 runtime (unchanged)
- 699 tests passing (was 562 in v0.3.0)
- 22 CLI commands (was 15)
- ~50 public API exports (was 34)
- Deep repair: 4 new modules, ~1500 lines of repair code

---

## [0.3.0] - 2026-03-11

### Added

**Health Score**
- `compute_health_score()` — 0-100 score with letter grade (A-F) and per-category breakdown (weights, stability, output, activations)
- `print_health_score()` — formatted ASCII bar chart output
- Per-condition penalty caps: WARN conditions capped at 15 pts, ERROR at 35 pts per category
- `HealthScore` type exported from public API

**HTML Report**
- `model-clinic report checkpoint.pt --output report.html` — full diagnostic HTML report
- 7 inline SVG visualizations: weight distribution histograms, layer norm drift bar chart, neuron activation histograms, attention entropy heatmap, dead neuron heatmap, before/after treatment comparison charts, health score gauge
- Suggested-fixes box: actionable recommendations derived directly from findings
- Self-contained single-file output (no external dependencies at render time)

**New CLI Commands** (added to v0.2.0's 10)
- `model-clinic validate` — verify a checkpoint loads and all tensors are finite
- `model-clinic report` — generate HTML diagnostic report
- `model-clinic compare` — compare health delta between two checkpoints (before/after metrics)
- `model-clinic demo` — examine a synthetic broken model without needing a real checkpoint

**Training Monitor**
- `ClinicMonitor` — call `monitor.check(model)` inside training loops to detect gradient explosion, neuron death, and layer collapse mid-training
- `ClinicTrainerCallback` — drop-in HuggingFace Trainer callback; plugs into any `transformers` training run
- `MonitorAlert` and `MonitorSummary` types exported from public API

**Treatment Pipelines**
- `create_pipeline([rx1, rx2, ...])` — chain multiple prescriptions into a single atomic operation
- `TreatmentPipeline` class with `.run()`, `.dry_run()`, and rollback support
- `examine_batch(paths, parallel=True)` — diagnose multiple checkpoints in one call
- `PipelineResult` type exported from public API

**Treatment Manifest**
- `TreatmentManifest` — records what changed, why, before/after checksums, timestamps
- Saved alongside treated checkpoint as `<name>.manifest.json`
- Enables full auditability of all applied fixes

**New Static Detectors** (expanded from 12 to 22)
- `moe_router_collapse` — detects expert imbalance in Mixture-of-Experts models (excludes non-MoE gate projections)
- `lora_merge_artifacts` — rank collapse detection via effective rank estimation (skips base models with no LoRA keys)
- `quantization_degradation` — post-GPTQ/AWQ/INT8/FP8 degradation checks (bf16 false-positive fixed)
- `head_redundancy` — identical or near-identical attention heads
- `token_collapse` — model consistently predicts the same token distribution
- `model_aging` — catastrophic forgetting / distribution drift from pretraining
- `representation_drift` — norm-based drift between consecutive layers
- `gradient_noise` — condition number estimation from weight SVD (embedding tables excluded; threshold 50K)
- `positional_encoding_issues` — anomalous positional embedding rows

**Synthetic Models**
- `make_healthy_mlp()` — deterministic healthy reference model for tests and demos
- `make_everything_broken()` — model with every detectable condition injected
- `SYNTHETIC_MODELS` dict — 11 named presets: healthy, dead-neurons, nan, exploding, norm-drift, collapsed, heavy-tails, duplicate-rows, stuck-gates, corrupted, everything-broken
- CLI: `model-clinic demo <preset>`, `model-clinic demo --list`, `model-clinic demo <preset> --treat`

**References System**
- Every condition links to relevant papers and guides via `get_references(condition)`
- Shown in `--explain` output and HTML reports

**CI / Packaging**
- `action.yml` — GitHub Actions CI plugin; gates PRs on model health score threshold
- JSON Schema for exam/report output (published in `schemas/`)
- `--explain` flag for `exam` and `treat` — shows why each fix is recommended and what the risk is
- `--verbose` / `-v` flag with per-detector progress indication
- `--example-prompts` flag bundles diverse test prompts for `--runtime` testing

**Calibration Fixes** (detector quality)
- `norm_drift` threshold raised from 0.5 to 1.5 (pretraining naturally drifts norms)
- `gradient_noise` threshold raised from 1K to 50K; embedding tables excluded
- `moe_router_collapse` excludes `gate_proj`/`gate_up` parameter names (non-MoE gates)
- `lora_merge_artifacts` skips checkpoints with no LoRA keys
- `quantization_degradation` no longer fires false positives on bf16 models

### Changed
- Health score penalty system uses per-condition caps to prevent single bad detector from dominating the score
- `--json` output now validates against published JSON Schema
- `pyproject.toml`: added `[project.urls]`, additional classifiers (Python 3.10/3.11/3.12, OS Independent, Debuggers, Typed), `wandb`/`mlflow`/`tensorboard` optional extras, sdist include list

### Stats
- 22 static detectors (was 12)
- 6 runtime detectors (unchanged)
- 322 tests passing (was 57)
- 15 CLI commands (was 10)
- 34 public API exports
- 27 source files, ~7600 lines of source
- 18 test files, ~3400 lines of tests

---

## [0.2.0] - 2025-12-01

### Added

**Static Detectors** (12 total)
- `nan_inf` — NaN or Inf values in any tensor
- `dead_neurons` — rows/columns with all-zero or near-zero activation
- `stuck_gate_closed` — gating parameters stuck in off position
- `stuck_gate_open` — gating parameters saturated in on position
- `exploding_norm` — parameter tensors with catastrophically large norms
- `vanishing_norm` — near-zero norms indicating dead or uninitialized parameters
- `heavy_tails` — kurtosis-based outlier detection (normal kurtosis ≈ 3)
- `norm_drift` — LayerNorm weight deviation from expected baseline of 1.0
- `saturated_weights` — tanh/sigmoid weights pushed into flat saturation region
- `identical_rows` — duplicate rows/columns indicating broken weight tying
- `attention_imbalance` — Q/K/V projection norm imbalance
- `dtype_mismatch` — mixed precision tensors within the same model

**Runtime Detectors** (6 total, requires transformers)
- `generation_collapse` — output token entropy below threshold (model always predicts same token)
- `low_coherence` — coherence scoring across diverse prompts
- `activation_nan_inf` — NaN/Inf in intermediate activations (hook-based)
- `activation_explosion` — layer activation norms far exceeding input norms
- `residual_explosion` — residual stream growing unboundedly through layers
- `weight_corruption` — all-zero tensors, constant tensors, majority-identical values

**Treatment System**
- `prescribe(findings)` — generate `Prescription` objects from findings
- `apply_treatment(state_dict, rx)` — apply a single prescription with before/after stats
- `rollback_treatment(state_dict, result)` — restore original values if treatment made things worse
- Conservative mode (`--conservative`) — only applies LOW risk fixes
- Dry-run mode (`--dry-run`) — shows what would change without modifying anything

**CLI Tools** (10 total)
- `model-clinic exam` — full diagnosis with optional treatment plan
- `model-clinic treat` — diagnose and apply fixes
- `model-xray` — per-parameter weight stats (shape, norm, sparsity, dtype)
- `model-diff` — parameter-by-parameter comparison between two checkpoints
- `model-health` — quick health check focused on dead neurons, norms, gates
- `model-surgery` — direct parameter modification (interactive REPL)
- `model-ablate` — systematically disable components and measure impact
- `model-neurons` — profile neuron activations across prompts
- `model-attention` — attention patterns per head per layer
- `model-logit-lens` — watch predictions form layer by layer

**Checkpoint Loading**
- `load_state_dict()` — unified loader for `.pt`/`.pth`, safetensors, HuggingFace hub, composite dicts
- `load_model()` — load full `nn.Module` with optional HuggingFace Auto classes
- `build_meta()` — extract `ModelMeta` (param count, dtype breakdown, architecture hints)
- `save_state_dict()` — save with optional safetensors format
- Nested checkpoint support: `model_state_dict`, `state_dict`, `module` keys auto-unwrapped
- Composite checkpoint support: multiple named state dicts in one file

**Output Formats**
- `--json` flag — machine-readable JSON output for CI pipelines
- `--quiet` flag — suppress progress output, results only

**Python API**
- `Finding`, `Prescription`, `TreatmentResult`, `ExamReport`, `ModelMeta` types
- `diagnose(state_dict)` — run all detectors, return list of `Finding`
- `REGISTRY` — custom condition registry for adding user-defined detectors and prescribers

**Extras**
- `[hf]` — HuggingFace transformers for runtime analysis and hub loading
- `[safetensors]` — safetensors file format support
- `[all]` — all optional dependencies

---

[0.4.0]: https://github.com/spartan8806/model-clinic/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/spartan8806/model-clinic/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/spartan8806/model-clinic/releases/tag/v0.2.0
