# Submission Reproducibility Checklist

This is the paper-submission-facing checklist summary. It separates what can be
fully regenerated from public release artifacts from what is intentionally
restricted for industrial, privacy, licensing, or commercial reasons.

## Reproducibility Boundary

| Item | Status | Submission wording |
| --- | --- | --- |
| Paper tables from released aggregate artifacts | Reproducible | The public package includes paper-facing JSON reports and `evaluation/paper_tables.py`, which regenerates Tables II-V from the released aggregate outputs. |
| Public benchmark links | Public | STARD and CSAID are public datasets, linked in `DATA.md` and `data/public_dataset_links.md`. |
| Internal training data | Restricted | Raw internal training examples are not released. We release preprocessing/split scripts, schema notes, and aggregate split/mining statistics. |
| Internal EVAL benchmark | Restricted | Raw EVAL queries, labels, and per-query retrieval outputs are not released. Main-paper EVAL results are released as aggregate metrics only. |
| Online A/B queries and evidence | Restricted | Raw user queries, evidence lists, randomized A/B pairs, and per-query judge reasons are not released. Aggregate preference statistics, judge prompt, randomization protocol, and statistical code are released. |
| Public base models | Public external | Users download Qwen base models from the official Hugging Face pages listed in `MODEL_ASSETS.md`; model weights are not vendored in this package. |
| Fine-tuned LoRA/merged checkpoints | Restricted | Fine-tuned models are commercial/internal assets derived from restricted data. Public base model references, training scripts, configs, and aggregate results are released. |
| From-scratch external rerun of all main tables | Partial | External users can rerun public benchmark/evaluation code if they provide equivalent data, retrieval service, and checkpoints. They cannot fully retrain/re-evaluate private-data results without restricted assets. |

## Checklist Answers

| Checklist topic | Answer | Notes |
| --- | --- | --- |
| Algorithm/model details | Yes | Paper method section plus `METHODS_APPENDIX.md` describe the retrieval/reranking pipeline, negative mining, metrics, and A/B procedure. |
| Assumptions | Yes | Fixed legal corpus, binary relevance labels, public base models, restricted internal data, restricted real-user A/B queries. |
| Proofs/theory | N/A | The paper is empirical and does not claim formal guarantees. |
| Dataset statistics | Yes/Partial | Public STARD/CSAID sizes and internal split statistics are documented. Restricted raw data is summarized but not released. |
| Public datasets | Yes | STARD: `https://github.com/oneal2000/STARD`; CSAID: `https://github.com/lyxx3rd/CSAID`. |
| Data preprocessing | Yes/Partial | Scripts and documented rules are included; exact restricted raw inputs are not included. |
| Training code | Yes | Training, mining, merge, and evaluation scripts are included with private paths parameterized. |
| Evaluation code | Yes | Standard evaluation, embedding tradeoff, online A/B judge, and statistical summary code are included. |
| Dependencies | Yes | `ENVIRONMENT.md`, `requirements.txt`, and `environment.yml` record the observed environment. |
| Hardware/runtime | Yes | Main runtimes are recovered from logs. Experiments used RTX 3090 GPUs. CPU/RAM, GPU memory, NVIDIA driver, and system CUDA version are recorded in `ENVIRONMENT.md`. |
| Hyperparameters | Yes/Partial | Final selected/tuned configurations are in scripts and `PAPER_NAMING_MAP.md`. Internal candidate variants are not exhaustively listed. |
| Randomness/statistics | Yes/Partial | Data split seed, A/B randomization seed, sign test, and Wilson CI are documented. Large-model results are single-run point estimates unless otherwise stated. |
| Result regeneration | Yes for tables from artifacts; partial for full reruns | `python evaluation/paper_tables.py` regenerates paper-facing tables from released aggregate JSON. Full from-scratch replication requires restricted data/checkpoints. |

## Suggested Submission Text

The reproducibility package releases code, configuration, public dataset links,
paper-facing aggregate reports, table-generation scripts, environment notes, and
statistical analysis code. Tables II-V can be regenerated from the released JSON
artifacts using `python evaluation/paper_tables.py`.

Some assets are not public: internal training data, the internal EVAL benchmark,
real-user A/B queries and evidence lists, per-query judge rationales, and
fine-tuned LoRA/merged checkpoints. These are restricted because they contain
proprietary industrial data, private user inputs, or commercial model assets.
For those components, the package provides methodology, scripts, schemas,
aggregate statistics, and reproducibility boundaries rather than raw artifacts.

The online A/B judge prompt was refined through a small human calibration and
review process on 20 pilot samples before the full run. This involved reviewing
representative examples and adjusting prompt wording/output schema; it is
methodological context, not a separately released dataset.
