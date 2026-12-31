# Reproducibility Checklist

This document follows the Machine Learning Reproducibility Checklist v2.0. It is
written for the public reproducibility package and distinguishes released
artifacts from restricted industrial or private assets.

## Models and Algorithms

| Checklist item | Answer | Comment |
| --- | --- | --- |
| Clear description of mathematical setting, algorithm, and/or model | Yes | See `METHODS_APPENDIX.md` and the paper method section. |
| Clear explanation of assumptions | Yes | Assumptions: fixed legal corpus, binary relevance labels, public base models, restricted internal training/EVAL data, and restricted real-user A/B queries. |
| Complexity analysis | Yes/Partial | `METHODS_APPENDIX.md` gives retrieval/reranking complexity; `ENVIRONMENT.md` includes recovered wall-clock runtimes. |

## Theoretical Claims

| Checklist item | Answer | Comment |
| --- | --- | --- |
| Clear statement of theoretical claims | N/A | The paper is empirical and does not make formal theoretical guarantees. |
| Complete proofs | N/A | No formal theorem/proof is claimed. |

## Datasets

| Checklist item | Answer | Comment |
| --- | --- | --- |
| Relevant statistics such as number of examples | Yes | See `DATA.md`, split reports, embedding tradeoff summaries, and standard-eval reports. |
| Train/validation/test split details | Yes | Positive split uses 9,932 train and 523 internal validation examples with seed 42; the internal validation split is used only for training-time checkpoint selection/early stopping. STARD test has 309 queries; CSAID test has 118 queries. |
| Excluded data and preprocessing steps | Yes/Partial | The package documents truncation, deduplication, query filtering, split procedure, and exact query-overlap removal. It also states that document-level, case-level, and temporal isolation are not claimed. Internal exclusions are summarized because raw internal data is restricted. |
| Link to downloadable dataset or simulation environment | Partial | Public benchmark links are provided for STARD (`https://github.com/oneal2000/STARD`) and CSAID (`https://github.com/lyxx3rd/CSAID`). Internal training/EVAL data and raw A/B queries are restricted for industrial/privacy reasons. |
| New data collection process and quality control | Partial | Internal data collection/annotation details are summarized at a high level because the raw data is restricted. |

## Shared Code

| Checklist item | Answer | Comment |
| --- | --- | --- |
| Specification of dependencies | Yes | `ENVIRONMENT.md`, `requirements.txt`, and `environment.yml` record the observed software environment. |
| Training code | Yes | See `reranker_training/`. Private data/model paths are represented by placeholders or environment variables. |
| Evaluation code | Partial | Standard evaluation and embedding tradeoff scripts only. |
| Pretrained/fine-tuned models | Partial | Public Qwen base model links are provided in `MODEL_ASSETS.md`. Fine-tuned LoRA adapters and merged checkpoints are not released because they are commercial/internal assets derived from restricted data. |
| README with result table and exact commands | Yes | `RUN_COMMANDS.md` maps results to commands and outputs. `python evaluation/paper_tables.py` regenerates Tables II-IV and public columns of Table V from released aggregate reports. |

## Experimental Results

| Checklist item | Answer | Comment |
| --- | --- | --- |
| Hyperparameter range, selection method, and final hyperparameters | Partial | Final selected/tuned configurations are in scripts and `PAPER_NAMING_MAP.md`. Do not imply that unreported internal candidate variants were never tried. |
| Exact number of training/evaluation runs | Partial | Most large runs appear to be single-run due to compute cost. State this explicitly and list any repeated/ablation runs. |
| Definition of measures/statistics | Partial | See `METHODS_APPENDIX.md` for standard metrics. |
| Central tendency and variation | Partial | Standard metrics are single-run point estimates. A/B analysis is restricted. State no multi-seed mean/std for costly 4B runs. |
| Average runtime or estimated energy cost | Partial | `ENVIRONMENT.md` includes recovered wall-clock runtimes. Energy consumption was not logged. |
| Computing infrastructure | Yes | `ENVIRONMENT.md` includes software, CPU/RAM observed from the release machine, RTX 3090 GPU class, GPU memory, NVIDIA driver, system CUDA version, process/GPU-count notes, and recovered runtimes. |
