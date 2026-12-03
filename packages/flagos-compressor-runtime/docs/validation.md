# Recorded inference and accuracy validation

The unchanged runtime and Compressor Python sources in this PR match the validated code by SHA-256. [validation-summary.json](validation-summary.json) records all 104 source hashes, 20 artifact/hardware results, original acceptance references and the separately retained evidence archive digest. This PR extraction does not claim another hardware run.

| Model / quantization | Platform | Fixed smoke | BF16 → quantized correct / 14,042 | Drop (pp) |
| --- | --- | --- | ---: | ---: |
| qwen3.6-27b-gptq-w4 | npu | 12/12 | 12169 → 12047 | 0.868822 |
| qwen3.6-27b-gptq-w4 | cuda | 12/12 | 12171 → 12035 | 0.968523 |
| qwen3.6-27b-awq-w4 | npu | 12/12 | 12169 → 12050 | 0.847458 |
| qwen3.6-27b-awq-w4 | cuda | 12/12 | 12171 → 12043 | 0.911551 |
| qwen3.6-27b-autoround-w4 | npu | 12/12 | 12170 → 12049 | 0.861701 |
| qwen3.6-27b-autoround-w4 | cuda | 12/12 | 12171 → 12048 | 0.875944 |
| qwen3.6-27b-gptq-w8 | npu | 12/12 | 12169 → 12175 | -0.042729 |
| qwen3.6-27b-gptq-w8 | cuda | 12/12 | 12171 → 12178 | -0.049850 |
| qwen3.6-35b-a3b-gptq-w4 | npu | 12/12 | 11558 → 11679 | -0.861701 |
| qwen3.6-35b-a3b-gptq-w4 | cuda | 12/12 | 11558 → 11693 | -0.961402 |
| qwen3.6-35b-a3b-awq-w4 | npu | 12/12 | 11558 → 11677 | -0.847458 |
| qwen3.6-35b-a3b-awq-w4 | cuda | 12/12 | 11558 → 11674 | -0.826093 |
| qwen3.6-35b-a3b-autoround-w4 | npu | 12/12 | 11558 → 11685 | -0.904430 |
| qwen3.6-35b-a3b-autoround-w4 | cuda | 12/12 | 11558 → 11691 | -0.947159 |
| qwen3.6-35b-a3b-gptq-w8 | npu | 12/12 | 11558 → 11576 | -0.128187 |
| qwen3.6-35b-a3b-gptq-w8 | cuda | 12/12 | 11558 → 11562 | -0.028486 |
| qwen3.6-35b-a3b-gptq-mixed | npu | 12/12 | 11558 → 11699 | -1.004130 |
| qwen3.6-35b-a3b-gptq-mixed | cuda | 12/12 | 11558 → 11705 | -1.046859 |
| deepseek-v4-flash-gptq-mixed | npu | 12/12 | 12346 → 12314 | 0.227888 |
| deepseek-v4-flash-gptq-mixed | cuda | 12/12 | 12328 → 12321 | 0.049850 |

Every row uses the complete frozen MMLU test split: 14,042 questions, 57 subjects and 5-shot prompts. INT8 requires a drop of at most 1 percentage point; INT4 at most 3. Negative drops indicate a higher score in that run, not statistical superiority. Mixed cases have no new numeric threshold: acceptance uses complete matched BF16/quantized scores, independently measured module sensitivity, explicit retention reasons and actual file composition. Qwen35 also uses its actual uniform INT4/INT8 controls.

Qwen NVIDIA runs use H20; DeepSeek NVIDIA uses H100. NPU uses Ascend 910C. All NPU cases have fixed-smoke evidence on the preferred NPU host; full accuracy also reuses valid matched evidence from other NPU hosts. Each acceptance checks the actual driver and core execution settings; results are not transferred between hardware platforms. Default profiles are Qwen TP2 and DeepSeek TP8, context4096, KV4GiB/rank and eager execution. DeepSeek NPU uses 24GiB/rank expert CPU offload.

The final DeepSeek NPU pair loses 32 net answers: 210 correct-to-wrong and 178 wrong-to-correct changes. Across 57 subjects, 19 decline, 17 are unchanged and 21 improve. The largest drops are college_physics (99→94/102, 4.901961pp), high_school_mathematics (217→205/270, 4.444444pp), and formal_logic (97→93/126, 3.174603pp). These regressions are retained in the mixed tradeoff review; they are not discarded or hidden by a new threshold. Actual mixed files shrink by 72.754673% against the matched text BF16 files. DeepSeek BF16 was converted from the supplied FP4/FP8 weights; it is not original training BF16.

Each case binds artifact inspection, packed/native execution, process identity, original responses and full per-question scores. Mixed cases observe both INT4 and INT8 execution; MoE audit proves the observed routed expert paths, not execution of every expert. Raw datasets, journals, logs, historical wheels and host orchestration are in the separate archive identified above. They are not runtime dependencies or public unit-test fixtures. Full per-case paths in the summary are relative to the archive validation directory.

The public checkout contains reusable code, fixed smoke inputs and small regression fixtures. Run the local tests and build checks described in [README](../README.md). Run [deployment examples](../examples/deepseek-serving.md) and the fixed suite before full accuracy evaluation when the actual serving path changes. Keep original failed/interrupted results as separate records. Overall release performance/compression qualification remains separate from these 20 inference/accuracy acceptances.
