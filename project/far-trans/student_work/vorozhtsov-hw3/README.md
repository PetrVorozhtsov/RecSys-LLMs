# Session 3 / HW3: risk-Encoder feature ablation

Pyotr Alekseyevich Vorozhtsov, FAR-Trans Lab. This continues the existing
seven-price-risk-feature question and tests the removal of five dimensions.
No training, news RAG, or official final-test data are used.

## Study and provenance

- `study_plan.json`: intervention frozen before new inference; exact input hashes.
- `hw3.py`: preparation, actual local inference, independent evaluation and audit.
- `test_hw3.py`: information masking and scorer invariance tests.
- `legacy/`: frozen HW2 implementation and the instructor's baseline code.
- `outputs/main7/`: reused genuine HW2 100-call experiment, explicitly not new HW3 calls.
- `outputs/ablation2/`: 100 fresh local requests with only volatility/drawdown history bands.
- `outputs/hw3/`: aggregate metrics, all nine methods' predictions and independent checks.
- `references/`: exact published instructor comparison and provenance; not our inference.
- `team_discussion.json`: current student confirmation and attributed discussion ideas.
- `submission/`: PDF, documented session export and self-contained archive.

Main and ablation use identical frozen users, dates, candidates, model hash and
decoding. Removed dimensions are masked in histories and excluded from scoring;
the mean over active dimensions retains a 0.25 risk-block weight. The seven-triple
output schema stays fixed. This is a joint feature-family removal, not a pure
prompt intervention or an independently isolated input/scoring intervention.

## Reproduce the delivered analysis

Python 3.10+ suffices for analysis; `reportlab` is needed for the PDF. Obtain the
four official FAR-Trans CSVs from https://researchdata.gla.ac.uk/1658/ separately.
Unzip the submission archive first: it includes the saved genuine responses,
frozen cases, features and original protocol. Public Git intentionally excludes
user-level outputs, AI-session logs, raw data and model weights.

```powershell
python hw3.py analyze --data-dir /path/to/FAR-Trans
python -m unittest test_hw3 -v
python -m unittest discover -s legacy -p 'test_*.py' -v
python -m unittest discover -s legacy/vendor -p 'test_*.py' -v
python build_report.py
```

For fresh ablation inference, preserve previous evidence and use a clean copy of
this project without `outputs/ablation2/responses.jsonl`. `prepare` deliberately
refuses to overwrite existing responses. Model/runtime assets are the same
pinned official Qwen GGUF / llama.cpp Vulkan assets as HW2. Place the HW2 resource
folder (containing `models/` and `runtime/manifest.json`) in the existing `hw 8/` resource directory in this workspace, or set `HW3_RESOURCE_ROOT` to that folder. The manifest contains
the exact local model and runtime paths; update those paths after relocation,
retaining hashes and recording platform changes. Model and runtime downloads
can be reproduced with the legacy `download_runtime.py` from a suitable resource
layout; the package does not silently download a model.

```powershell
$env:HW3_RESOURCE_ROOT = '/path/to/HW2-resource-folder'
python hw3.py prepare --data-dir /path/to/FAR-Trans
python hw3.py infer
python hw3.py analyze --data-dir /path/to/FAR-Trans
```

The loopback-only server is local, uses no paid API and persists each attempt.
Inference resumes compatible saved requests; it does not retry bad answers to
improve measured scores. New inference is not required to replay the delivered
results. Report actual model-version, hardware and timing changes on another
machine. Stop the exact server process recorded in `runtime/server.pid` after
inference if you started it.

## Interpretation and student verification

All-user nDCG includes empty truth as zero; the nonempty mean and count are
separate. Reused main-run timing and new-ablation timing are labelled separately.
Published instructor LLM results form an attributed reference comparison, not a
new local run or a paired comparison with our risk Encoder.

The student confirmed independently repeating the HW2 and HW3 checks and manually
validating the selected dataset and numerical examples. The report records the
cohort-39 nDCG calculation and the 11.0204% drawdown example. Bulk checks remain
automated; the human confirmation is preserved in the updated session export.
The student also confirmed reading references [1-5], [8] and [9] in full;
references [6] and [7] are technical sources consulted by Codex. Each reference
has a role annotation in the final PDF. The comparison with Nosov distinguishes
the risk Encoder from his direct Ranker and attributes his reported results.

The final PDF has five main pages and one bibliography page. Its verification
link pins student_verify.py to commit 35146c488a08beaea56d8db79017ab1c56c178cd.
The full journal and deterministic 20-row spot-check evidence accompany the
local archive; no new model inference was needed for the report revision.

The individual PDF and AI-session export must be sent through the course channel;
publishing this branch alone does not submit the homework.

## Student verification of 20 raw records

See [STUDENT_VERIFY.md](STUDENT_VERIFY.md) for student_verify.py and its full-journal mode.
