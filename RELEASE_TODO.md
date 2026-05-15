# Release TODO

Use this checklist before uploading the reproducibility package.

## Data and Privacy

- [x] Add public dataset links for STARD and CSAID in
  `data/public_dataset_links.md`.
- [x] Treat the internal EVAL split as restricted and release aggregate metrics
  only.
- [x] Do not publish raw internal training files unless approved.
- [x] Do not publish raw internal EVAL files or per-query EVAL retrieval
  outputs.
- [x] Do not publish raw online A/B user queries, evidence lists, or per-query
  judge explanations unless approved by privacy/licensing review.
- [x] Do not publish per-query hard-negative mining reports; keep only aggregate
  mining statistics.
- [x] No raw examples are included. If examples are later needed, create a small
  manually reviewed anonymized sample set rather than using raw logs.

## Code Cleanup

- [x] Keep local absolute paths replaced with environment variables or public
  model identifiers.
- [x] Remove private service endpoints or mark them as local placeholders.
- [x] Check that no API keys or credentials appear in scripts or notebooks.
- [x] Remove generated caches, logs, `.pid`, `.pyc`, and model-output folders
  from the public package.
- [x] Ensure all shell scripts are executable or document how to run them with
  `bash`.

## Environment

- [x] Fill exact software versions observed from the `swift` conda environment.
- [x] Add `requirements.txt` or `environment.yml`.
- [x] Add approximate wall-clock runtimes recovered from logs.
- [x] Add exact CPU/RAM, GPU memory, NVIDIA driver, and system CUDA version from
  machine inventory.

## Models

- [x] Confirm public base model names and links for Qwen3-Embedding-0.6B,
  Qwen3-Embedding-4B, Qwen3-Reranker-0.6B, and Qwen3-Reranker-4B.
- [x] Do not release fine-tuned LoRA adapters or merged checkpoints.
- [x] Explain that fine-tuned models are commercial/internal assets derived from
  restricted data; keep scripts plus aggregate evaluation artifacts public.

## Paper/Checklist Alignment

- [x] Ensure every paper table has a matching command/output in
  `RUN_COMMANDS.md`.
- [ ] Ensure all claims about public datasets and internal data match the final
  paper wording.
- [x] State clearly that most large model training results are single-run point
  estimates if no multi-seed runs were performed.
- [x] Keep online A/B statistics framed as deployment-oriented supplementary
  evidence, not a replacement for standard retrieval metrics.
