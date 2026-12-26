# HIP-Forge v7 Core Slots, Action Gating, and Auto-Split Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `HIP-Forge v6.3` to `v7` with tiered core computation/memory `@SLOT` regions on 4 representative operator families (5 pilot ops), strict per-tier action gating and jitter-safe unpromoted protection, surgical Gate 0 launch-bounds false-positive repair, and `--regime-mode single` conflict-driven auto-splitting with full 5-op Holdout verification across both local `Qwen3.8` and high-reasoning `gpt-6.2-sol` on BW1000.

**Architecture:** `optimization/hip_gfx936_library.py` adds tiered `core`/`epilogue` metadata, static slot guards, and 4 high-impact core loop slots while keeping unpatched default kernels byte-identical to `v6.3` (`make_mmac_gemm_kmaj_hip` remains out of `SKELETON_CATALOG` for clean `vs Oracle` attribution). `optimization/hip_verifier.py` strips comments, `__launch_bounds__(...)`, and block-thread `constexpr` constants prior to `SINGLE_SHAPE_HARDCODED_DIMENSION` scanning. `optimization/hip_multishape.py` adds `ast.Mod` (`%`) support and `regime_mode="single"` routing persisted into `MultiShapePortfolio` / `PORTFOLIO_META` so dev shapes and unseen `configs/hip_v7_pilot_holdout_v1.json` shapes route identically. `agent/hip_skeleton_agent.py` enforces per-tier slot gating, skeleton-promotion slot-lock resets, `+5` unpromoted headroom priority, first-jitter retry preservation, and single-regime conflict-driven splitting (`6` rounds start, `+2` per split, cap `12`).

**Architecture Diagram:**

```mermaid
graph TD
    subgraph "Config & Specs"
        H7["configs/hip_v7_pilot_holdout_v1.json"]
        R1["configs/hip_multishape_regimes_v1.json"]
    end

    subgraph "Optimization Layer"
        LIB["optimization/hip_gfx936_library.py<br/>4 core @SLOTs + tier/brace/#define guards"]
        VER["optimization/hip_verifier.py<br/>Gate 0 block-thread constant exemption"]
        MS["optimization/hip_multishape.py<br/>regime_mode=single + ast.Mod + split routing"]
    end

    subgraph "Agent & Verification Layer"
        AG["agent/hip_skeleton_agent.py<br/>Per-tier slot gate + jitter_strikes + auto-split"]
        AUD["analysis/hip_skeleton_audit.py<br/>v7 audit + zero-secret check"]
        SUM["analysis/hip_thesis_summary.py<br/>v7 dual-model + equal-round prefix table"]
    end

    H7 --> AG
    R1 --> MS
    LIB --> AG
    VER --> AG
    MS --> AG
    AG --> AUD
    AUD --> SUM
```

**Tech Stack:** Python 3.10+, `unittest`, ROCm/DTK 25.04.2 `hipcc` (`gfx936` / Wave64 / 80 CU), `hipprof`, local vLLM (`Qwen3.8-Flash-Next`) & OpenAI `/v1/responses` (`gpt-6.2-sol`, `reasoning={"effort":"high"}`).

**Spec:** [2026-12-25-hip-forge-v7-core-slots-and-autosplit-design.md](file:///D:/Job/毕业设计/docs/superpowers/specs/2026-12-25-hip-forge-v7-core-slots-and-autosplit-design.md)

## Global Constraints

- **GPU isolation:** BW1000 runs MUST use idle compute cards strictly in `{4, 5, 6, 7}`; NEVER touch Cards `0–3` (reserved for local `Qwen3.8-Flash-Next` vLLM). Always verify `rocm-smi --showpids` and `--showuse` before launching.
- **Filesystem & git isolation:** All remote BW1000 files live strictly under `/srv/hlk-learning/hip-multishape-v3-20261223/overlay/`; NEVER write to `/` or touch `/srv/shaowenjie-storage/hlk`. Locally NEVER touch or stage parallel Codex uncommitted files (`agent/generation.py`, `agent/hip_roles.py`, `agent/responses_api.py`, `agent/source_campaign.py`, etc.).
- **Credential hygiene:** Pass `OPENAI_API_KEY` exclusively via environment variable; NEVER persist API keys or `x-openai-actor-authorization` headers into code, receipts, logs, or JSON archives.
- **Byte-identical default baselines & clean attribution:** Unpatched skeleton HIP code MUST remain functionally/byte-identical to `v6.3` (including `double_buffer`'s in-loop branch so model-authored hoisting is cleanly attributed). `make_mmac_gemm_kmaj_hip` stays OUT of `SKELETON_CATALOG`.
- **Strict gates preserved:** NEVER relax Gate 2 numerical tolerances (`atol=0` on Add+ReLU, `1e-5` on ReduceSum, `D05` dual-rounding on MatMul+Bias+SiLU), Gate 3 thresholds (`d <= 0.1`, `iqr <= 0.1`), read-only input guards, or anti-`==` split rules. Keep `formal_performance_eligible=false` and separate `Agent` vs `Oracle (NO LLM)`.
- **Windows PowerShell 5.1 shell:** Local commands run in Windows PowerShell 5.1 (no `&&`/`||`, use `;` and `$LASTEXITCODE`). Remote SSH scripts pipe via `tr -d '\r' | bash`.

## Review Focus

1. **Braces inside HIP string literals or comments during `apply_slot_patch` balance check:** A model comment like `// unroll } note` or `/* { */` must NOT falsely fail or falsely mask unbalanced real braces in C++ code; Task 1 tests comment/string stripping before brace counting.
2. **Real dimension hardcoding near a `constexpr` block-thread line in `hip_verifier.py`:** Exempting `__launch_bounds__(512)` and `constexpr int TPR = 512;` must NOT exempt an actual tensor-dimension hardcode like `if (row < 512)` or `int col = idx % 1024;` in the same kernel; Task 2 tests both pass (block constant) and reject (loop bound literal) on the same source.
3. **Modulo by zero or negative divisor in `eval_nonneg_int` after adding `ast.Mod`:** A malformed custom split like `N % 0 >= 1` or `N % -8 >= 1` must raise `ValueError`, never `ZeroDivisionError` or silently pass; Task 3 tests invalid modulo divisors and valid `N % 8 >= 1` routing.
4. **Coder hallucinating a locked `epilogue` slot or unknown `slot_id` despite Judge prompt omission:** Even if an LLM ignores `editable_slots` and emits `action="slot_patch"` targeting a locked `GEMM_EPILOGUE`, `run_skeleton_campaign` must reject it at Gate 0 before compilation with an actionable diagnostic (and NOT charge `epilogue_slot_fail_cap` twice); Task 4 tests hard execution-side enforcement.
5. **Single-regime portfolio deserialization & Holdout routing with chained custom splits:** When `all_shapes` splits twice (e.g., `all_shapes -> small_numel` and `all_shapes -> odd_tail`), `synthesize_candidate_files` -> `PORTFOLIO_META` must preserve `regime_mode="single"` and route unseen Holdout shapes (`H01`/`H02`) without crashing or falling back to `prior` regime names; Task 3 and Task 4 test end-to-end Holdout routing.

---

### Task 1: Tiered Core `@SLOT` Regions and Static Guards in `hip_gfx936_library.py`

**Files:**
- Modify: [optimization/hip_gfx936_library.py](file:///D:/Job/毕业设计/optimization/hip_gfx936_library.py#L80-L175), [L240-L410](file:///D:/Job/毕业设计/optimization/hip_gfx936_library.py#L240-L410), [L1545-L1655](file:///D:/Job/毕业设计/optimization/hip_gfx936_library.py#L1545-L1655), [L1815-L1855](file:///D:/Job/毕业设计/optimization/hip_gfx936_library.py#L1815-L1855), [L3445-L3549](file:///D:/Job/毕业设计/optimization/hip_gfx936_library.py#L3445-L3549)
- Test: [tests/test_hip_gfx936_library.py](file:///D:/Job/毕业设计/tests/test_hip_gfx936_library.py)

**Interfaces:**
- Consumes: Existing `make_add_relu_hip`, `make_reduce_sum_hip`, `make_layernorm_hip`, `make_mmac_gemm_v2_hip`, `extract_slots`, `apply_slot_patch`, `describe_slots_for_source`.
- Produces:
  - `_SLOT_METADATA: dict[str, dict[str, Any]]` mapping every `slot_id` to `{"tier": "core" | "epilogue", "max_chars": int, "description": str}` (`core` = `8192`, `epilogue` = `4096`).
  - `extract_slots(hip_source: str) -> dict[str, dict[str, Any]]` returning `"tier"` and `"max_chars"` alongside `"slot_id"`, `"start_line"`, `"end_line"`, `"body"`, `"description"`.
  - `describe_slots_for_source(hip_source: str, *, allowed_slot_ids: set[str] | None = None) -> list[dict[str, Any]]` returning `[{"slot_id", "tier", "max_chars", "description", "current_code"}, ...]`.
  - `apply_slot_patch(hip_source: str, slot_id: str, replacement_code: str) -> str` enforcing per-tier `max_chars`, rejecting `#define`/`#undef`/`#include`, and verifying balanced `{}` after stripping C/C++ comments and string/char literals.
  - 4 new `core` slots: `ELEMENTWISE_MAIN_LOOP` (replaces `ADD_RELU_VEC4` in `make_add_relu_hip`), `REDUCE_MAIN_LOOP` (replaces `REDUCE_VEC8_ACCUM` in `make_reduce_sum_hip`), `LAYERNORM_STATS_REDUCE` (in `make_layernorm_hip` for `half_regs` and `two_pass`, coexisting with `LAYERNORM_AFFINE`), and `GEMM_K_LOOP_SCHEDULE` (in `make_mmac_gemm_v2_hip` for `reg_prefetch` and `double_buffer`, coexisting with `GEMM_EPILOGUE`; `sync` has only `GEMM_EPILOGUE`).

- [ ] **Step 1: Write failing tests for tiered core slots and static guards**

Add `test_v7_core_slots_extraction_tiers_and_guards` to [tests/test_hip_gfx936_library.py](file:///D:/Job/毕业设计/tests/test_hip_gfx936_library.py):

```python
def test_v7_core_slots_extraction_tiers_and_guards(self) -> None:
    from optimization.hip_gfx936_library import (
        apply_slot_patch,
        describe_slots_for_source,
        extract_slots,
        make_add_relu_hip,
        make_layernorm_hip,
        make_mmac_gemm_v2_hip,
        make_reduce_sum_hip,
    )

    # 1. Core slot presence & tier classification across all 4 pilot families
    ar_slots = extract_slots(make_add_relu_hip(block_threads=256, vec_width=8, items_per_thread=2).hip_source)
    self.assertIn("ELEMENTWISE_MAIN_LOOP", ar_slots)
    self.assertNotIn("ADD_RELU_VEC4", ar_slots)
    self.assertEqual(ar_slots["ELEMENTWISE_MAIN_LOOP"]["tier"], "core")
    self.assertEqual(ar_slots["ELEMENTWISE_MAIN_LOOP"]["max_chars"], 8192)

    rs_slots = extract_slots(make_reduce_sum_hip(threads_per_row=64, rows_per_block=4, vec_width=8, accum_mode="fp32").hip_source)
    self.assertIn("REDUCE_MAIN_LOOP", rs_slots)
    self.assertNotIn("REDUCE_VEC8_ACCUM", rs_slots)
    self.assertEqual(rs_slots["REDUCE_MAIN_LOOP"]["tier"], "core")

    for cm in ("half_regs", "two_pass"):
        ln_slots = extract_slots(make_layernorm_hip(threads_per_row=64, rows_per_block=1, vec_width=8, cache_mode=cm).hip_source)
        self.assertIn("LAYERNORM_STATS_REDUCE", ln_slots)
        self.assertIn("LAYERNORM_AFFINE", ln_slots)
        self.assertEqual(ln_slots["LAYERNORM_STATS_REDUCE"]["tier"], "core")
        self.assertEqual(ln_slots["LAYERNORM_AFFINE"]["tier"], "epilogue")

    for pipe in ("reg_prefetch", "double_buffer"):
        mm_src = make_mmac_gemm_v2_hip(bm=64, bn=64, bk=32, wm=2, wn=2, pipeline=pipe).hip_source
        mm_slots = extract_slots(mm_src)
        self.assertIn("GEMM_K_LOOP_SCHEDULE", mm_slots)
        self.assertIn("GEMM_EPILOGUE", mm_slots)
        self.assertEqual(mm_slots["GEMM_K_LOOP_SCHEDULE"]["tier"], "core")
        self.assertEqual(mm_slots["GEMM_EPILOGUE"]["tier"], "epilogue")

    sync_slots = extract_slots(make_mmac_gemm_v2_hip(bm=64, bn=64, bk=32, wm=2, wn=2, pipeline="sync").hip_source)
    self.assertNotIn("GEMM_K_LOOP_SCHEDULE", sync_slots)
    self.assertIn("GEMM_EPILOGUE", sync_slots)

    # 2. Static guards: #define/#include rejection, unbalanced braces, comment-brace tolerance, per-tier char caps
    mm_src = make_mmac_gemm_v2_hip(bm=64, bn=64, bk=32, wm=2, wn=2, pipeline="double_buffer").hip_source
    with self.assertRaisesRegex(ValueError, "preprocessor|#define"):
        apply_slot_patch(mm_src, "GEMM_K_LOOP_SCHEDULE", "#define HIP_DIM_K 16\ncompute_tile(0);")
    with self.assertRaisesRegex(ValueError, "unbalanced"):
        apply_slot_patch(mm_src, "GEMM_K_LOOP_SCHEDULE", "for (int kt = 0; kt < num_k_tiles; ++kt) { compute_tile(0);")
    # Review Focus #1: braces inside comments or string literals must NOT break balance check
    comment_ok = apply_slot_patch(
        mm_src,
        "GEMM_K_LOOP_SCHEDULE",
        "// note: ignore unmatched } in comment\n/* and { in block comment */\nfor (int kt = 0; kt < num_k_tiles; ++kt) {\n    compute_tile(kt & 1);\n}\n",
    )
    self.assertIn("compute_tile(kt & 1);", comment_ok)
    with self.assertRaisesRegex(ValueError, "4096"):
        apply_slot_patch(mm_src, "GEMM_EPILOGUE", "return hlk_f32_to_f16_rn(acc_val); // " + "x" * 4100)
    ok_5k = apply_slot_patch(mm_src, "GEMM_K_LOOP_SCHEDULE", "// " + ("a" * 5000) + "\ncompute_tile(0);")
    self.assertIn("compute_tile(0);", ok_5k)
    with self.assertRaisesRegex(ValueError, "8192"):
        apply_slot_patch(mm_src, "GEMM_K_LOOP_SCHEDULE", "// " + ("a" * 8200) + "\ncompute_tile(0);")

    # 3. describe_slots_for_source filtering & metadata
    desc_core_only = describe_slots_for_source(mm_src, allowed_slot_ids={"GEMM_K_LOOP_SCHEDULE"})
    self.assertEqual([d["slot_id"] for d in desc_core_only], ["GEMM_K_LOOP_SCHEDULE"])
    self.assertEqual(desc_core_only[0]["tier"], "core")
```

- [ ] **Step 2: Run unit test to verify it fails**

Run: `python -m unittest tests.test_hip_gfx936_library -v`
Expected: FAIL (`AssertionError: 'ELEMENTWISE_MAIN_LOOP' not found`).

- [ ] **Step 3: Implement `_SLOT_METADATA`, comment/string-aware brace guard, `#define/#undef/#include` rejection, and the 4 core slots in `optimization/hip_gfx936_library.py`**

1. In [optimization/hip_gfx936_library.py](file:///D:/Job/毕业设计/optimization/hip_gfx936_library.py#L3445-L3549):
   - Define `_SLOT_METADATA` covering all existing `epilogue` slots (`SILU_MATH`, `SWIGLU_MATH`, `SOFTMAX_EXP`, `LAYERNORM_AFFINE`, `RMSNORM_SCALE`, `RES_RMSNORM_SCALE`, `GEMM_EPILOGUE`, plus legacy `ADD_RELU_VEC4`/`REDUCE_VEC8_ACCUM` aliases with `tier="epilogue", max_chars=4096`) and the 4 new `core` slots (`ELEMENTWISE_MAIN_LOOP`, `REDUCE_MAIN_LOOP`, `LAYERNORM_STATS_REDUCE`, `GEMM_K_LOOP_SCHEDULE` with `tier="core", max_chars=8192`, including exact visible local variable names in `description`).
   - Add helper `_check_balanced_braces(code: str) -> None` that strips `//...`, `/*...*/`, `"..."`, and `'...'` before verifying `{`/`}` running depth never goes negative and ends at `0`.
   - In `apply_slot_patch`: enforce `max_chars` from `_SLOT_METADATA` (fallback `4096`), reject `#define`, `#undef`, `#include` (via regex `^\s*#\s*(?:define|undef|include)\b` with `re.M`), and call `_check_balanced_braces(code)`.
   - Update `extract_slots` to include `"tier"` and `"max_chars"`, and update `describe_slots_for_source(hip_source, *, allowed_slot_ids=None)` to filter when `allowed_slot_ids is not None` and return `"tier"` and `"max_chars"`.
2. Add the 4 core slot markers without altering a single generated C++ instruction when unpatched:
   - `make_add_relu_hip` (`vec_width == 8`): wrap the `#pragma unroll / for (int it = 0; it < {items_per_thread}; ++it) { ... }` block with `// @SLOT:ELEMENTWISE_MAIN_LOOP` ... `// @END_SLOT:ELEMENTWISE_MAIN_LOOP`, removing the inner `ADD_RELU_VEC4` markers.
   - `make_reduce_sum_hip` (`vec_width == 8`): wrap `for (int i = lane_in_row; i < n_vec; i += TPR) { ... }` with `// @SLOT:REDUCE_MAIN_LOOP` ... `// @END_SLOT:REDUCE_MAIN_LOOP`, removing the inner `REDUCE_VEC8_ACCUM` markers.
   - `make_layernorm_hip`: wrap the mean + centered-variance stats loops (producing `mean` and `inv_std` while keeping `aligned_vec8`, `cache_v`, `tail_h`, and the final affine writeback outside) in both `half_regs` (`aligned_vec8` fast path) and `two_pass` with `// @SLOT:LAYERNORM_STATS_REDUCE` ... `// @END_SLOT:LAYERNORM_STATS_REDUCE`. Keep `LAYERNORM_AFFINE` untouched inside `slot_layernorm_affine`.
   - `make_mmac_gemm_v2_hip`:
     - In `pipeline == "reg_prefetch"`, wrap `if (k_full_tiles > 0) { prefetch_ab(0); ... for (int kt = 0; kt < k_full_tiles; ++kt) { ... } }` inside `if (full_mn && aligned_ab)` with `// @SLOT:GEMM_K_LOOP_SCHEDULE` ... `// @END_SLOT:GEMM_K_LOOP_SCHEDULE` (keeping K-tail masked loop locked outside).
     - In `pipeline == "double_buffer"`, wrap `if (num_k_tiles > 0) { ... } for (int kt = 0; kt < num_k_tiles; ++kt) { ... }` byte-identically with `// @SLOT:GEMM_K_LOOP_SCHEDULE` ... `// @END_SLOT:GEMM_K_LOOP_SCHEDULE`.
     - Leave `pipeline == "sync"` and `make_mmac_gemm_kmaj_hip` untouched.
3. Update any existing unit test in [tests/test_hip_skeleton_agent.py](file:///D:/Job/毕业设计/tests/test_hip_skeleton_agent.py) that referenced removed slot IDs (`ADD_RELU_VEC4` / `REDUCE_VEC8_ACCUM`) to use `ELEMENTWISE_MAIN_LOOP` / `REDUCE_MAIN_LOOP` (or `SILU_MATH`) if applicable.

- [ ] **Step 4: Run unit tests to verify all pass**

Run: `python -m unittest tests.test_hip_gfx936_library tests.test_hip_skeleton_agent -v`
Expected: ALL tests PASS (zero regressions).

- [ ] **Step 5: Commit**

```powershell
git add optimization/hip_gfx936_library.py tests/test_hip_gfx936_library.py tests/test_hip_skeleton_agent.py
git commit -m "feat(v7): add tiered core HIP @SLOT regions and static brace/macro guards"
```

---

### Task 2: Surgical Gate 0 False-Positive Fix in `hip_verifier.py`

**Files:**
- Modify: [optimization/hip_verifier.py](file:///D:/Job/毕业设计/optimization/hip_verifier.py#L305-L330)
- Test: [tests/test_hip_gfx936_library.py](file:///D:/Job/毕业设计/tests/test_hip_gfx936_library.py)

**Interfaces:**
- Consumes: Existing `preflight_hip_variant` in `optimization/hip_verifier.py`.
- Produces: Helper `_strip_launch_and_thread_constants(code: str) -> str` used strictly inside `SINGLE_SHAPE_HARDCODED_DIMENSION` scanning so comments (`//...`, `/*...*/`), `__launch_bounds__(...)`, and block/wavefront `constexpr int (TPR|BT|BLOCK_THREADS|THREADS|NUM_WAVES)\s*=\s*\d+` declarations are masked out before checking `shape_exclusive_large` literals, while all tensor-dimension literals in loop bounds, index math, and array sizes remain strictly rejected.

- [ ] **Step 1: Write failing tests covering both false-positive exemption and real-hardcoding rejection**

Add `test_v7_gate0_exempts_launch_bounds_but_rejects_real_dim_hardcode` to [tests/test_hip_gfx936_library.py](file:///D:/Job/毕业设计/tests/test_hip_gfx936_library.py):

```python
def test_v7_gate0_exempts_launch_bounds_but_rejects_real_dim_hardcode(self) -> None:
    from optimization.hip_gfx936_library import make_reduce_sum_hip
    from optimization.hip_multishape import HIPRegimeVariant
    from optimization.hip_seed_extractor import build_task_abi_contract
    from optimization.hip_verifier import preflight_hip_variant
    from optimization.shape_registry import load_shape_spec, task_shapes

    abi = build_task_abi_contract("reduce_sum_v1")
    all_shapes = task_shapes(load_shape_spec("configs/thesis_dev_v2_shapes.json"), "reduce_sum_v1")

    # 1. Valid 512-thread and 1024-thread skeletons must PASS Gate 0 even when M=512 / N=1024 exist in the regime
    for tpr, rpb in ((64, 8), (512, 1), (1024, 1)):
        kern = make_reduce_sum_hip(
            symbol=f"rs_t{tpr}_r{rpb}",
            threads_per_row=tpr,
            rows_per_block=rpb,
            vec_width=8,
            accum_mode="fp32",
        )
        var = HIPRegimeVariant("all_shapes", kern.hip_source, kern.launch_spec, kern.primitive_id)
        rep = preflight_hip_variant(abi, var, all_shapes)
        self.assertTrue(rep["passed"], f"Expected pass for TPR={tpr}, RPB={rpb}, got {rep['errors']}")

    # 2. Review Focus #2: real tensor-dimension hardcode in loop body alongside __launch_bounds__(512) MUST STILL FAIL
    bad_kern = make_reduce_sum_hip(symbol="rs_bad_hardcode", threads_per_row=512, rows_per_block=1, vec_width=8, accum_mode="fp32")
    bad_src = bad_kern.hip_source.replace("if (row >= HIP_DIM_M)", "if (row >= 512 || row >= HIP_DIM_M)", 1)
    bad_var = HIPRegimeVariant("all_shapes", bad_src, bad_kern.launch_spec, bad_kern.primitive_id)
    bad_rep = preflight_hip_variant(abi, bad_var, all_shapes)
    self.assertFalse(bad_rep["passed"])
    self.assertTrue(any(e["code"] == "SINGLE_SHAPE_HARDCODED_DIMENSION" for e in bad_rep["errors"]))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_hip_gfx936_library.TestHipGfx936Library.test_v7_gate0_exempts_launch_bounds_but_rejects_real_dim_hardcode -v`
Expected: FAIL (`SINGLE_SHAPE_HARDCODED_DIMENSION` falsely rejects `TPR=64, RPB=8` and `TPR=512/1024`).

- [ ] **Step 3: Implement `_strip_launch_and_thread_constants(code: str) -> str` in `optimization/hip_verifier.py`**

In [optimization/hip_verifier.py](file:///D:/Job/毕业设计/optimization/hip_verifier.py#L305-L330):
- Strip `//...` and `/*...*/` comments, `__launch_bounds__\s*\([^)]*\)`, and `constexpr\s+int\s+(?:TPR|BT|BLOCK_THREADS|THREADS|NUM_WAVES)\s*=\s*\d+\s*;` into spaces before running the `shape_exclusive_large` literal regex.
- Do NOT exempt arbitrary numeric literals in `if (...)`, `for (...)`, indexing, or array sizes.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest tests.test_hip_gfx936_library tests.test_hip_skeleton_agent -v`
Expected: ALL tests PASS.

- [ ] **Step 5: Commit**

```powershell
git add optimization/hip_verifier.py tests/test_hip_gfx936_library.py
git commit -m "fix(gate0): exempt launch_bounds and block-thread constants from dim-hardcode check"
```

---

### Task 3: Single-Regime Mode, `ast.Mod` Split Expressions, and `v7` Pilot Holdout Spec

**Files:**
- Create: [configs/hip_v7_pilot_holdout_v1.json](file:///D:/Job/毕业设计/configs/hip_v7_pilot_holdout_v1.json)
- Modify: [optimization/hip_multishape.py](file:///D:/Job/毕业设计/optimization/hip_multishape.py#L45-L70), [L175-L290](file:///D:/Job/毕业设计/optimization/hip_multishape.py#L175-L290), [L475-L545](file:///D:/Job/毕业设计/optimization/hip_multishape.py#L475-L545), [L740-L884](file:///D:/Job/毕业设计/optimization/hip_multishape.py#L740-L884)
- Test: [tests/test_hip_skeleton_agent.py](file:///D:/Job/毕业设计/tests/test_hip_skeleton_agent.py)

**Interfaces:**
- Consumes: `configs/paired_agent_holdout_v1.json` (read-only reference, untouched), existing `classify_operator_shape`, `partition_task_shapes`, `MultiShapePortfolio`, `synthesize_candidate_files`, `initialize_portfolio_from_generated_hip`.
- Produces:
  - `configs/hip_v7_pilot_holdout_v1.json`: independent 5-task holdout spec preserving `matmul_v1`, `layernorm_compat_v1`, `reduce_sum_v1` `H01`/`H02` verbatim and adding `add_relu_fp16_v1` (`H01=[524288]`, `H02=[3000007]`) and `matmul_bias_silu_v1` (`H01=[320, 640, 320]`, `H02=[768, 1536, 384]`).
  - `_eval_ast_int`: supports `ast.Mod` (`%`) with strict `right <= 0 -> ValueError`.
  - `classify_operator_shape(..., regime_mode: str = "prior")` and `partition_task_shapes(..., regime_mode: str = "prior")`: when `regime_mode == "single"`, assigns `base_regime = "all_shapes"` (`skip_default_search=False`, `bottleneck_prior="auto_discovered_from_single_root"`) before applying `custom_splits`. Rejects any `regime_mode` not in `("prior", "single")`.
  - `MultiShapePortfolio(..., regime_mode: str = "prior")` and `initialize_portfolio_from_generated_hip(..., regime_mode: str = "prior")`: persist `"regime_mode"` inside `PORTFOLIO_META` and pass `regime_mode=PORTFOLIO_META.get("regime_mode", "prior")` inside synthesized `generated.py` `build()`.

- [ ] **Step 1: Create `configs/hip_v7_pilot_holdout_v1.json`**

Write [configs/hip_v7_pilot_holdout_v1.json](file:///D:/Job/毕业设计/configs/hip_v7_pilot_holdout_v1.json) with `"spec_version": "hip-v7-pilot-holdout-v1"`, copying the 3 tasks (`matmul_v1`, `layernorm_compat_v1`, `reduce_sum_v1`) verbatim from `configs/paired_agent_holdout_v1.json` and adding:
- `add_relu_fp16_v1`: `H01` (`values=[524288]`, `axes=["N"]`, `bucket="medium"`, `stage="prefill"`), `H02` (`values=[3000007]`, `axes=["N"]`, `bucket="large"`, `stage="throughput"`).
- `matmul_bias_silu_v1`: `H01` (`values=[320, 640, 320]`, `axes=["M", "N", "K"]`, `bucket="medium"`, `stage="prefill"`), `H02` (`values=[768, 1536, 384]`, `axes=["M", "N", "K"]`, `bucket="large"`, `stage="throughput"`).
Verify `configs/paired_agent_holdout_v1.json` remains untouched.

- [ ] **Step 2: Write failing tests for `ast.Mod`, `regime_mode="single"`, Holdout spec loading, and portfolio serialization**

Add `test_v7_single_regime_mode_mod_expr_and_pilot_holdout` to [tests/test_hip_skeleton_agent.py](file:///D:/Job/毕业设计/tests/test_hip_skeleton_agent.py):

```python
def test_v7_single_regime_mode_mod_expr_and_pilot_holdout(self) -> None:
    from optimization.hip_gfx936_library import make_add_relu_hip
    from optimization.hip_multishape import (
        HIPRegimeVariant,
        classify_operator_shape,
        eval_nonneg_int,
        initialize_portfolio_from_generated_hip,
        partition_task_shapes,
        synthesize_candidate_files,
    )
    from optimization.hip_seed_extractor import build_task_abi_contract
    from optimization.shape_registry import load_shape_spec, task_shapes

    # 1. Review Focus #3: ast.Mod valid + zero/negative divisor rejection
    self.assertEqual(eval_nonneg_int("N % 8", {"N": 1003}), 3)
    self.assertEqual(eval_nonneg_int("N % 8", {"N": 1024}), 0)
    with self.assertRaises(ValueError):
        eval_nonneg_int("N % 0", {"N": 1003})
    with self.assertRaises(ValueError):
        eval_nonneg_int("N % -8", {"N": 1003})

    # 2. Single-regime root + chained custom splits including modulo odd-tail
    rs_shapes = task_shapes(load_shape_spec("configs/thesis_dev_v2_shapes.json"), "reduce_sum_v1")
    root_grouped = partition_task_shapes("reduce_sum_v1", rs_shapes, regime_mode="single")
    self.assertEqual(list(root_grouped.keys()), ["all_shapes"])
    self.assertEqual(len(root_grouped["all_shapes"]), 10)

    splits = [
        {"parent_regime": "all_shapes", "child_regime": "odd_tail", "expr": "N % 8", "op": ">=", "threshold": 1},
        {"parent_regime": "all_shapes", "child_regime": "short_row", "expr": "N", "op": "<=", "threshold": 256},
    ]
    split_grouped = partition_task_shapes("reduce_sum_v1", rs_shapes, custom_splits=splits, regime_mode="single")
    self.assertEqual({r["shape_id"] for r in split_grouped["odd_tail"]}, {"M04"})
    self.assertEqual({r["shape_id"] for r in split_grouped["short_row"]}, {"S01", "S02", "M03"})

    # 3. Review Focus #5: portfolio metadata persists regime_mode='single' & routes v7 pilot holdout cleanly
    h_spec = load_shape_spec("configs/hip_v7_pilot_holdout_v1.json")
    h_tasks = {t["task_key"] for t in h_spec["tasks"]}
    self.assertEqual(
        h_tasks,
        {"add_relu_fp16_v1", "reduce_sum_v1", "layernorm_compat_v1", "matmul_v1", "matmul_bias_silu_v1"},
    )
    ar_abi = build_task_abi_contract("add_relu_fp16_v1")
    k0 = make_add_relu_hip(symbol="ar_c0", block_threads=256, vec_width=8, items_per_thread=1)
    c0_var = HIPRegimeVariant("__default__", k0.hip_source, k0.launch_spec, k0.primitive_id)
    port = initialize_portfolio_from_generated_hip(
        "add_relu_fp16_v1", ar_abi, c0_var, shape_spec="configs/hip_v7_pilot_holdout_v1.json", regime_mode="single"
    )
    ar_splits = [{"parent_regime": "all_shapes", "child_regime": "small_numel", "expr": "NUMEL", "op": "<=", "threshold": 65536}]
    port = port.with_variant(
        HIPRegimeVariant("small_numel", k0.hip_source, k0.launch_spec, k0.primitive_id),
        extra_splits=ar_splits,
    )
    files = synthesize_candidate_files(port)
    self.assertIn("'regime_mode': 'single'", files["hip_portfolio_config.py"].decode("utf-8"))
    self.assertIn('regime_mode=PORTFOLIO_META.get("regime_mode", "prior")', files["generated.py"].decode("utf-8"))
    # Verify unseen holdout H01/H02 route cleanly under single mode
    h_ar = task_shapes(h_spec, "add_relu_fp16_v1")
    r_h01 = classify_operator_shape("add_relu_fp16_v1", h_ar[0]["values"], custom_splits=ar_splits, regime_mode="single")
    r_h02 = classify_operator_shape("add_relu_fp16_v1", h_ar[1]["values"], custom_splits=ar_splits, regime_mode="single")
    self.assertEqual(r_h01["regime_id"], "all_shapes")
    self.assertEqual(r_h02["regime_id"], "all_shapes")
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m unittest tests.test_hip_skeleton_agent.TestHipSkeletonAgentAndFullLibrary.test_v7_single_regime_mode_mod_expr_and_pilot_holdout -v`
Expected: FAIL (`ValueError: disallowed operator in launch expression: Mod`).

- [ ] **Step 4: Implement `ast.Mod` and `regime_mode="single"` in `optimization/hip_multishape.py`**

1. In `_eval_ast_int`: add `if isinstance(node.op, ast.Mod):` validating `right > 0` else raising `ValueError("modulo requires positive integer divisor")`, returning `left % right`.
2. In `classify_operator_shape` and `partition_task_shapes`: add keyword parameter `regime_mode: str = "prior"`. Validate `regime_mode in ("prior", "single")`. When `regime_mode == "single"`, set `base_regime = "all_shapes"` and `meta = {"skip_default_search": False, "bottleneck_prior": "auto_discovered_from_single_root"}` before running `custom_splits`.
3. Add `regime_mode: str = "prior"` field to `MultiShapePortfolio` (preserved in `with_variant`, `to_summary_dict`, `synthesize_candidate_files` -> `PORTFOLIO_META`, and `generated.py` `classify_operator_shape(..., regime_mode=PORTFOLIO_META.get("regime_mode", "prior"))`) and `initialize_portfolio_from_generated_hip(..., regime_mode: str = "prior")`.

- [ ] **Step 5: Run tests to verify pass**

Run: `python -m unittest tests.test_hip_gfx936_library tests.test_hip_skeleton_agent -v`
Expected: ALL tests PASS.

- [ ] **Step 6: Commit**

```powershell
git add configs/hip_v7_pilot_holdout_v1.json optimization/hip_multishape.py tests/test_hip_skeleton_agent.py
git commit -m "feat(v7): add --regime-mode single routing, ast.Mod split support, and v7 pilot holdout spec"
```

---

### Task 4: Per-Tier Action Gating, Jitter Protection, Auto-Split Inheritance, and CLI Wiring in `hip_skeleton_agent.py`

**Files:**
- Modify: [agent/hip_skeleton_agent.py](file:///D:/Job/毕业设计/agent/hip_skeleton_agent.py#L710-L1080), [L1490-L1715](file:///D:/Job/毕业设计/agent/hip_skeleton_agent.py#L1490-L1715), [L1718-L2380](file:///D:/Job/毕业设计/agent/hip_skeleton_agent.py#L1718-L2380), [L2488-L2630](file:///D:/Job/毕业设计/agent/hip_skeleton_agent.py#L2488-L2630)
- Test: [tests/test_hip_skeleton_agent.py](file:///D:/Job/毕业设计/tests/test_hip_skeleton_agent.py)

**Interfaces:**
- Consumes: Task 1's `describe_slots_for_source(..., allowed_slot_ids=...)` and `extract_slots(...)[sid]["tier"]`; Task 3's `regime_mode` in `partition_task_shapes` & `MultiShapePortfolio` and `configs/hip_v7_pilot_holdout_v1.json`.
- Produces:
  - `_unlocked_slot_ids_for_regime(task_key: str, hip_source: str, st: Mapping[str, Any], *, core_slot_fail_cap: int = 2, epilogue_slot_fail_cap: int = 1) -> set[str]`: returns currently permitted `slot_id`s for a regime (`core` unlocked once `promoted_count >= 1` and `slot_failures[sid] < 2`; `epilogue` unlocked only once `promoted_count >= 1`, `skeleton_attempts >= (2 if task_key in ("matmul_v1", "matmul_bias_silu_v1") else 1)`, and `slot_failures[sid] < 1`).
  - `_compute_optimization_headroom(..., conflict_signal: Mapping[str, Any] | None = None)`: raises `promoted_count == 0` base bonus from `+3` to `+5`, and adds `+4` (`"pareto_conflict_needs_split"`) when `conflict_signal` is active.
  - `run_skeleton_campaign(..., regime_mode: str = "prior", holdout_spec: str | Path | None = None, core_slot_fail_cap: int = 2, epilogue_slot_fail_cap: int = 1)` and CLI flags `--regime-mode {prior,single}` and `--holdout-spec <path>`.
  - `LiveBW1000EvaluationEngine(..., holdout_spec: str | Path = "configs/paired_agent_holdout_v1.json")` and `evaluate_final` forwarding `portfolio.regime_mode` when constructing Holdout portfolios.

- [ ] **Step 1: Write failing unit tests covering per-tier slot gating, locked-slot hard rejection, skeleton-promotion reset, jitter retry, and single-regime auto-split**

Add two comprehensive mock-transport/mock-engine tests to [tests/test_hip_skeleton_agent.py](file:///D:/Job/毕业设计/tests/test_hip_skeleton_agent.py):
1. `test_v7_tiered_slot_gating_lock_reset_and_jitter_protection`:
   - On `matmul_v1`, verify after 1 promoted skeleton (`skeleton_attempts == 1`), `editable_slots` contains `GEMM_K_LOOP_SCHEDULE` (`tier="core"`) and omits `GEMM_EPILOGUE` (`tier="epilogue"`).
   - **Review Focus #4**: Have mock Coder hallucinate `action="slot_patch", slot_id="GEMM_EPILOGUE"` while locked → verify Gate 0 rejects before compilation with diagnostic mentioning `"locked"` and `epilogue` is NOT compiled.
   - After 2 failed `GEMM_K_LOOP_SCHEDULE` attempts → verify `GEMM_K_LOOP_SCHEDULE` locks (`use_slot` drops to `False` if no other slot unlocked).
   - Promote a second skeleton (`skeleton_attempts == 2`) → verify `slot_failures` resets to `{}` (`GEMM_K_LOOP_SCHEDULE` re-unlocked AND `GEMM_EPILOGUE` now unlocked).
   - Fail `GEMM_EPILOGUE` once → verify it locks immediately (`epilogue_slot_fail_cap == 1`).
   - On an unpromoted regime (`promoted_count == 0`), return `unstable` with `min_sp=2.40` on both initial and reconfirm pass → verify `jitter_strikes == 1`, `consecutive_failures == 0` (spared from cooldown), and the candidate's `knobs` are NOT added to `tried_knobs`. Verify a 2nd consecutive jitter increments `consecutive_failures` to `1`.
2. `test_v7_single_regime_autosplit_parent_inheritance_and_budget`:
   - Run `run_skeleton_campaign(..., task_key="add_relu_fp16_v1", from_scratch=True, regime_mode="single", rounds=0, allow_custom_splits=True, max_custom_splits=3, holdout_spec="configs/hip_v7_pilot_holdout_v1.json")`.
   - Verify initial plan has `rounds == 6`, single regime `"all_shapes"`.
   - R1 promotes skeleton `pvar` on `"all_shapes"`.
   - R2 returns Gate 3 `conflict_signal` (`gain_shapes=["L01","L02","L03","L04"]`, `loss_shapes=["S01","S02"]`) → verify `conflict_signal` includes `"shape_dims"`, `consecutive_failures` stays `0`, `slot_failures` does NOT increment, and next Judge payload headroom includes `"pareto_conflict_needs_split"`.
   - R3 emits `split_rule_json` (`NUMEL <= 65536` -> `small_numel`) → verify `rounds` increases from `6` to `8` (and capped at `12` even after 3 splits), `portfolio.variants["small_numel"]` inherits `pvar` (`parent_bundle_id` re-registered), and `regime_state["small_numel"]["promoted_count"] == 0` (retaining `+5` priority).

- [ ] **Step 2: Run new tests to verify they fail**

Run: `python -m unittest tests.test_hip_skeleton_agent.TestHipSkeletonAgentAndFullLibrary.test_v7_tiered_slot_gating_lock_reset_and_jitter_protection tests.test_hip_skeleton_agent.TestHipSkeletonAgentAndFullLibrary.test_v7_single_regime_autosplit_parent_inheritance_and_budget -v`
Expected: FAIL (`TypeError: unexpected keyword argument 'regime_mode'`).

- [ ] **Step 3: Implement v7 gating, jitter protection, auto-split inheritance, and CLI flags in `agent/hip_skeleton_agent.py`**

1. Add `_unlocked_slot_ids_for_regime(...)` and wire it into both `j_payload` (`rv["editable_slots"]`) and Coder (`use_slot` + `c_payload["editable_slots"]` + pre-materialization hard check in `run_skeleton_campaign` rejecting any locked `slot_id` at Gate 0).
2. Update `_compute_optimization_headroom`: `promoted_count == 0 -> +5` (was `+3`), active `conflict_signal -> +4` (`"pareto_conflict_needs_split"`).
3. Update `SYSTEM_JUDGE_SLOT*` / `SYSTEM_CODER_SLOT` prompts so Judge/Coder prefer `core` slots over `epilogue` slots when both are unlocked.
4. Update `evaluate_candidate` `conflict_signal` payload to attach `"shape_dims"` (per-shape axis values + `NUMEL` from `regime_shapes`). Keep Gate 3 `reconfirmed` trigger (`not loss_shapes and not gain_shapes and any(st == "unstable") and max(min_sp.values(), default=0.0) >= 1.15`) and `keep = (not loss_shapes) and bool(gain_shapes)` intact.
5. In `run_skeleton_campaign`:
   - Add `regime_mode: str = "prior"`, `holdout_spec: str | Path | None = None`, `core_slot_fail_cap: int = 2`, `epilogue_slot_fail_cap: int = 1`.
   - When `regime_mode == "single"`, auto-enable `allow_custom_splits = True`, default `max_custom_splits = max(int(max_custom_splits), 3)`, pass `regime_mode="single"` to `partition_task_shapes` and `initialize_portfolio_from_generated_hip`, and set `rounds = 6` when `rounds == 0` with split bonus `+2` capped at `12`.
   - Track per-regime `skeleton_attempts`, `slot_failures`, `jitter_strikes`; reset `slot_failures = {}` on any kept `instantiate_skeleton`; do NOT increment `slot_failures` or `consecutive_failures` on `conflict_signal` or first `jitter_strike` (unpromoted regime with `max(min_sp) >= 1.50` after reconfirm); skip appending `knobs` to `tried_knobs` when spared by `jitter_strikes == 1`.
   - On custom split `(pr, cr)`: if `pr` has promoted `pvar` in `portfolio.variants`, assign `portfolio = portfolio.with_variant(HIPRegimeVariant(cr, pvar.hip_source, pvar.launch_spec, pvar.primitive_id, parent_regime_source=pvar.parent_regime_source, round_index=pvar.round_index), extra_splits=[sp])`, re-register `parent_bundle_id` via `engine.register_portfolio(portfolio)`, migrate `cr`'s `shape_timings`/`shape_min_vs_g0`, and initialize `regime_state[cr]["promoted_count"] = 0` (`skeleton_attempts = 0`, `slot_failures = {}`, `jitter_strikes = 0`).
   - Record `regime_mode`, `holdout_spec`, `core_slot_attempts`, `core_slot_promoted`, `epilogue_slot_attempts`, `epilogue_slot_promoted`, `jitter_spared_retries` in `plan` and `cost_ledger`.
6. Update `LiveBW1000EvaluationEngine.__init__` and `evaluate_final` to accept `holdout_spec` (default `"configs/paired_agent_holdout_v1.json"`) and propagate `portfolio.regime_mode` into `initialize_portfolio_from_generated_hip` when building Holdout bundles.
7. Wire `--regime-mode` (`choices=("prior", "single")`, default `"prior"`) and `--holdout-spec` (default `"configs/paired_agent_holdout_v1.json"`) in `main()`.

- [ ] **Step 4: Run full local unit test suite**

Run: `python -m unittest tests.test_hip_gfx936_library tests.test_hip_skeleton_agent -v`
Expected: ALL tests PASS (zero regressions, all new v7 tests PASS).

- [ ] **Step 5: Commit**

```powershell
git add agent/hip_skeleton_agent.py tests/test_hip_skeleton_agent.py
git commit -m "feat(v7): add per-tier slot gating, jitter retry protection, and single-regime auto-split"
```

---

### Task 5: Audit & Thesis Summary Support for `v7` (`core` vs `epilogue` Slots & Equal-Round Prefix)

**Files:**
- Modify: [analysis/hip_skeleton_audit.py](file:///D:/Job/毕业设计/analysis/hip_skeleton_audit.py)
- Modify: [analysis/hip_thesis_summary.py](file:///D:/Job/毕业设计/analysis/hip_thesis_summary.py)
- Test: [tests/test_hip_skeleton_agent.py](file:///D:/Job/毕业设计/tests/test_hip_skeleton_agent.py)

**Interfaces:**
- Consumes: `v7` `trajectory.json` schema produced by Task 4 (`plan.regime_mode`, `cost_ledger.core_slot_promoted`, `rounds[i].attempts[-1].kept`, `rounds[i].attempts[-1].regime_geomean_vs_g0`, `holdout`).
- Produces:
  - `audit_skeleton_campaign` in `analysis/hip_skeleton_audit.py`: validates `v7` trajectories cleanly (including `regime_mode="single"`, `holdout_spec`, and zero secret leaks).
  - `compute_prefix_geomean_vs_c0(trajectory: Mapping[str, Any], max_round: int) -> float` in `analysis/hip_thesis_summary.py`: replays kept promotions up to `round <= max_round` to compute the exact equal-budget prefix speedup for `single` vs `prior` comparison alongside the final endpoint.
  - Section `1.2.4` in `analysis/hip_thesis_summary.py` (`HIP-Forge v7`: 5-op core-slot dual-model vs `Oracle` table + `rmsnorm_v1` jitter regression + 2-op `single` vs `prior` equal-round & endpoint table, guarded cleanly when `results/hip_v7_core_slots_20261226/` is present).

- [ ] **Step 1: Write failing test for `v7` audit and equal-round prefix summary**

Add `test_v7_audit_and_equal_round_prefix_summary` to [tests/test_hip_skeleton_agent.py](file:///D:/Job/毕业设计/tests/test_hip_skeleton_agent.py) verifying `audit_skeleton_campaign` returns `PASS` on a `v7` `regime_mode="single"` run directory (with `core_slot_promoted` and zero secret leak) and `compute_prefix_geomean_vs_c0` accurately reflects only promotions at `round <= max_round`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_hip_skeleton_agent.TestHipSkeletonAgentAndFullLibrary.test_v7_audit_and_equal_round_prefix_summary -v`
Expected: FAIL (`ImportError: cannot import name 'compute_prefix_geomean_vs_c0'`).

- [ ] **Step 3: Update `analysis/hip_skeleton_audit.py` and `analysis/hip_thesis_summary.py`**

- In `analysis/hip_skeleton_audit.py`: ensure `v7` `plan.regime_mode`, `plan.holdout_spec`, and `cost_ledger` `core_slot_*`/`epilogue_slot_*` fields are audited cleanly without false errors.
- In `analysis/hip_thesis_summary.py`: add `compute_prefix_geomean_vs_c0(trajectory, max_round)` and Section `1.2.4` summarizing `results/hip_v7_core_slots_20261226/` (if directory exists) with separate `Qwen3.8`, `gpt-6.2-sol`, `Oracle`, `core_slot_promoted`, Holdout `H01`/`H02`, and equal-round vs endpoint `single` mode columns.

- [ ] **Step 4: Run tests and syntax check**

Run: `python -m unittest tests.test_hip_gfx936_library tests.test_hip_skeleton_agent -v; python -m py_compile optimization/hip_gfx936_library.py optimization/hip_verifier.py optimization/hip_multishape.py agent/hip_skeleton_agent.py analysis/hip_skeleton_audit.py analysis/hip_thesis_summary.py`
Expected: ALL tests PASS and `py_compile` exits 0.

- [ ] **Step 5: Commit**

```powershell
git add analysis/hip_skeleton_audit.py analysis/hip_thesis_summary.py tests/test_hip_skeleton_agent.py
git commit -m "feat(v7): add audit checks and thesis summary support for core slots and equal-round single-mode prefix"
```

---

### Task 6: BW1000 Silicon Smoke Test, Dual-Model Pilot Campaign, Audit, and Archival

**Files:**
- Remote sync target: `/srv/hlk-learning/hip-multishape-v3-20261223/overlay/` (Cards `{4, 5, 6, 7}` ONLY)
- Local archive: `results/hip_v7_core_slots_20261226/`
- Regenerated outputs: `results/hip_thesis_summary_20261224/REPORT.md`, `summary.json`
- Doc update: [docs/BW1000多形状HIP源码Agent优化系统设计方案.md](file:///D:/Job/毕业设计/docs/BW1000多形状HIP源码Agent优化系统设计方案.md) (append Section 15)

**Interfaces:**
- Consumes: Committed Tasks 1–5 synced to `/srv/hlk-learning/hip-multishape-v3-20261223/overlay/`.
- Produces: Audited (`PASS`, 0 secret leaks) `v7` dual-model silicon archives for:
  1. 5 main pilot ops (`add_relu_fp16_v1`, `reduce_sum_v1`, `layernorm_compat_v1`, `matmul_v1`, `matmul_bias_silu_v1`) × 2 models (`Qwen3.8`, `gpt-6.2-sol`) under `--regime-mode prior --holdout-spec configs/hip_v7_pilot_holdout_v1.json`;
  2. 1 jitter regression (`rmsnorm_v1`) × 2 models;
  3. 2 auto-split pilots (`add_relu_fp16_v1`, `reduce_sum_v1`) × 2 models under `--regime-mode single --holdout-spec configs/hip_v7_pilot_holdout_v1.json`.

- [ ] **Step 1: Sync modified files to BW1000 overlay and run remote unit tests + DTK `hipcc` 4-core-slot compile smoke test**

Sync individual files via `scp` (no brace expansion) to `/srv/hlk-learning/hip-multishape-v3-20261223/overlay/`, verify `rocm-smi --showpids` and `--showuse` on Cards 4–7 (NEVER touch 0–3), run remote `unittest`, and compile + Gate-2-verify 1 real `core`-slot patch per pilot family (`ELEMENTWISE_MAIN_LOOP`, `REDUCE_MAIN_LOOP`, `LAYERNORM_STATS_REDUCE`, `GEMM_K_LOOP_SCHEDULE` on both `reg_prefetch` and `double_buffer`) on an idle card in `{4,5,6,7}`.
Expected: Remote unit tests PASS and 5/5 core-slot smoke compiles + Gate 2 checks PASS.

- [ ] **Step 2: Run `v7` dual-model pilot matrix on BW1000 Cards 4–7 (parallel across idle cards)**

Launch queued runs in `/srv/hlk-learning/hip-multishape-v3-20261223/overlay/results/hip_v7_core_slots_20261226/` with `--from-scratch --enable-slot-patch --allow-custom-splits --rounds 0 --cooldown-failures 2 --holdout-spec configs/hip_v7_pilot_holdout_v1.json`:
- `qwen38_prior/`: 5 pilot ops + `rmsnorm_v1` (local `http://127.0.0.1:8003/v1`, `Qwen3.8-Flash-Next`)
- `gpt62sol_prior/`: 5 pilot ops + `rmsnorm_v1` (`--wire-api responses --reasoning-effort high`, env-only `OPENAI_API_KEY`, `--extra-header x-openai-actor-authorization=local-image-extension`)
- `qwen38_single/` & `gpt62sol_single/`: `add_relu_fp16_v1`, `reduce_sum_v1` with `--regime-mode single --max-custom-splits 3`

Run `python -m analysis.hip_skeleton_audit <run_dir>` on every completed run.
Expected: Every run exits 0 and audits `PASS`.

- [ ] **Step 3: Download sanitized archives to `results/hip_v7_core_slots_20261226/` and verify zero secret leaks**

Pull `trajectory.json`, `campaign_plan.json`, `device-selection.json`, `audit.json` (excluding massive raw `.hsaco`/temp dirs), then run a local Python scan asserting zero occurrences of API keys or `x-openai-actor-authorization` across every archived file.
Expected: 16/16 runs audited `PASS`, `0` secret leaks.

- [ ] **Step 4: Regenerate thesis summary & append Section 15 to design doc, then commit**

Run `python -m analysis.hip_thesis_summary`, verify Section `1.2.4` accurately reports:
- Core slot promotions & `vs Oracle` comparisons (reporting negative findings honestly if any op stays below `Oracle`),
- `rmsnorm_v1` & `layernorm_compat_v1` `tall_narrow` recovery,
- `single` vs `prior` equal-round prefix and final endpoint results (dev + Holdout `H01`/`H02`).
Append Section 15 to [docs/BW1000多形状HIP源码Agent优化系统设计方案.md](file:///D:/Job/毕业设计/docs/BW1000多形状HIP源码Agent优化系统设计方案.md), run `git diff --check`, and commit (never staging parallel Codex files).

```powershell
git add results/hip_v7_core_slots_20261226 results/hip_thesis_summary_20261224 docs/BW1000多形状HIP源码Agent优化系统设计方案.md
git commit -m "results(v7): archive dual-model core-slot and single-regime auto-split BW1000 pilot"
```
