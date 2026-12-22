# Documentation release notes

## 0.2.0

### New pages

No new top-level pages were added in this release.

### Updated pages

**Reference**

- `reference/cli.md` — Added `--devices` option for parallel shard execution to both `convert` and `quantize` commands. Added a parallel quantize example.
- `reference/formats.md` — Added MXFP8 E4M3 and NVFP4 input format entries and their recognition rules.
- `reference/compatibility.md` — Updated source checkpoint compatibility to include MXFP8 and NVFP4. Added DeepSeek V4.1 and MiMo V2.5 model-family rows.
- `reference/selectors.md` — Added selector-local mixed quantization syntax under Constraints.
- `reference/recipes.md` — Added calibrated mixed quantization recipe example.

**How-to guides**

- `how-to/convert-fp4-fp8-to-bf16.md` — Extended prerequisites, inspect, and fallback sections to cover MXFP8 and NVFP4 source formats.
- `how-to/calibrate-models.md` — Added note that `--devices` is not supported for calibrated methods.
- `how-to/handle-model-families.md` — Added DeepSeek V4.1 and MiMo V2.5 sections.
- `how-to/per-selector-quantization.md` — Existing mixed calibration section covers selector-local syntax; no structural change.

**Configuration**

- `conf.py` — Updated `release` from `0.1.0` to `0.2.0`.

### Infrastructure

- `requirements.txt` — added `sphinx-llm>=0.2.1` and `sphinx-intl`
- `conf.py` — enabled `sphinx_llm.txt` extension; generates `llms.txt` and `llms-full.txt` on HTML build
- `conf.py` — added bilingual announcement banner (English / Chinese) with llms.txt URL and copy button
- `_static/css/custom.css` — banner layout and copy button styles; language switching via `:lang()` selector
- `_static/js/custom.js` — copy-to-clipboard handler for banner button

## 0.1.0

Initial documentation site covering installation, tutorial, conversion, quantization, calibration, per-selector mode, model families, validation, CLI reference, formats, selectors, recipes, output files, and compatibility.
