# Paper Alignment Audit

Checked against `Beyond_Recall_Saturation.pdf`.

## Shallow Fixes Already Applied

- Added `PAPER_NAMING_MAP.md` to map historical experiment names to paper names.
- Added paper-facing JSON aliases under `evaluation/reports/paper_named/`.
- Updated top-level guide files to refer to paper Table II/III/IV/V names.

## Name Mapping Risks

1. Paper Table II reports the final selected/tuned configuration for each
   method family. For `Epoch-dynamic`, this corresponds to:

   ```text
   1C_epoch_dynamic_round1_external_best_0p6b_standard_eval.json
   ```

2. For `Online-dynamic`, this corresponds to:

   ```text
   1D_v2_online_dynamic_schedule_0_1_2_2_2_0p6b_standard_eval.json
   ```

3. Paper Table III uses paper-facing names:

   ```text
   Stage3 (epoch-dynamic) = Qwen_Reranker_Stage3A_v1
   Stage3 (online dynamic) = Qwen_Reranker_Stage3B_v1
   ```

## Code/Artifact Logic Notes Before Public Release

1. `evaluation/paper_tables.py` is the paper-facing table generator. The
   historical notebook that included intermediate ablation rows is not included
   in the public package.

2. Many scripts still use historical path names such as
   `ablation_1abcd_0p6b`, `1B_base_reranker`, `Stage3A`, and `Stage3B`.
   This is acceptable for provenance if `PAPER_NAMING_MAP.md` is kept, but the
   README should make clear that these are internal engineering names.

3. Local absolute model/data paths and private service URLs have been
   sanitized from release artifacts. Scripts that need a private retrieval
   service require `RAG_URL` to be set explicitly.

4. The paper states CSAID as an evaluation benchmark. `DATA.md` and
   `data/public_dataset_links.md` now include the public CSAID repository:
   `https://github.com/lyxx3rd/CSAID`.

5. The package includes the online A/B judge script, aggregate statistics, and
   `online_ab_test/judge_prompt.md`. The human calibration/review process is
   described at a high level in `online_ab_test/ONLINE_AB_RELEASE_POLICY.md`,
   including the paper's 20-sample pilot calibration count. Raw queries,
   evidence lists, calibration examples, and per-query judge rationales remain
   restricted.

6. The paper Table V reports win rate and p-value only, while the package
   aggregate JSON also contains Wilson CI and side-assignment checks. This is
   not a contradiction; it is extra reproducibility information.

7. The paper reports average positives per query as 1.90. `DATA.md` records it
   as a paper-facing value, but the package should include or generate the exact
   statistic from the final cleaned data if release allows.

8. Raw training data, raw internal EVAL data, and raw A/B queries are restricted.
   The public package should therefore contain aggregate metrics and scripts,
   not per-query retrieval/mining/judge artifacts.

9. Fine-tuned LoRA adapters and merged checkpoints are not released because they
   are commercial/internal assets derived from restricted data. The public
   package therefore supports methodological review through code, settings,
   aggregate metrics, and paper-facing result tables rather than full external
   rerun of the private models.

## Current Consistency Notes

- Paper tables II-V match `evaluation/paper_tables.py` output from released
  aggregate JSON artifacts.
- The release boundary is consistent with the paper's industrial setting:
  internal training data, internal EVAL, real-user query/evidence artifacts, and
  fine-tuned checkpoints are not public.
- The package now mirrors the paper's key leakage caveat: exact query overlaps
  with held-out benchmark queries are removed before negative mining, but
  document-level, case-level, and temporal isolation are not claimed.
