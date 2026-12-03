# DeepSeek-V4-Flash deployment and fixed smoke

These commands preserve the validated text-only NPU/CUDA launch profiles. Install the unchanged official FL package and the external Compressor runtime as described in [README](../README.md). Both profiles have complete fixed smoke and full paired accuracy evidence; see [validation](../docs/validation.md). Verify available devices and model paths before starting a service. Both use TP8, context4096, KV4GiB/rank and eager execution; the NPU profile additionally requires 24GiB/rank expert CPU offload and sufficient host memory.

在所选平台的新 shell 中准备路径；按实际挂载修改，输出目录必须不存在。
下面端口为示例，使用前确认没有被占用。`DS_API_PID` 留在同一 shell 中供 smoke 使用。

```bash
cd /work/compressor/packages/flagos-compressor-runtime
DS_MODEL=/models/deepseek-v4-flash-gptq-mixed-domain-c384
DS_REPORTS=/reports/deepseek-mixed-new-run
mkdir "$DS_REPORTS"
mkdir "$DS_REPORTS/audit"
```

## Ascend NPU

此配置两侧各设置 24 GiB/rank 专家 CPU 卸载，必须有足够宿主内存。这里只卸载
`experts`；两个卸载兼容开关须同时开启，GDN 和 grouped MoE 候选保持关闭。

```bash
env VLLM_PLUGINS=fl,flagos_compressor \
  VLLM_FL_PLATFORM=ascend VLLM_USE_V2_MODEL_RUNNER=1 \
  USE_FLAGGEMS=0 USE_C_EXTENSION=0 GLOO_SOCKET_IFNAME=lo \
  HCCL_NPU_SOCKET_PORT_RANGE=auto VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
  VLLM_WEIGHT_OFFLOADING_DISABLE_UVA=1 FLAGOS_COMPRESSOR_NPU_OFFLOAD_SWAP=1 \
  FLAGOS_COMPRESSOR_NPU_FAST_GDN=0 FLAGOS_COMPRESSOR_NPU_GDN_FP32_SOLVE=0 \
  FLAGOS_COMPRESSOR_NPU_GDN_HOST_SOLVE=0 FLAGOS_COMPRESSOR_NPU_GROUPED_MOE=0 \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  FLAGOS_COMPRESSOR_AUDIT_DIR="$DS_REPORTS/audit" \
  /flagos/bin/vllm serve "$DS_MODEL" \
  --host 127.0.0.1 --port 20702 --served-model-name deepseek-candidate \
  --dtype bfloat16 --tensor-parallel-size 8 \
  --max-model-len 4096 --max-num-seqs 4 --max-num-batched-tokens 4096 \
  --kv-cache-memory-bytes 4294967296 --gpu-memory-utilization 0.9 \
  --enforce-eager --generation-config vllm \
  --no-enable-chunked-prefill --no-async-scheduling --no-enable-prefix-caching \
  --hf-overrides '{"architectures":["CompressorDeepseekV4ForCausalLM"]}' \
  --cpu-offload-gb 24 --cpu-offload-params experts \
  --quantization flagos_compressor_npu > "$DS_REPORTS/serve.log" 2>&1 &
DS_API_PID=$!
```

## NVIDIA GPU

这组命令对应八卡 H100 的无 CPU 卸载配置。CUDA 使用独立的
`CompressorDeepseekV4CUDAForCausalLM`，量化 Linear/MoE 均显式选 Marlin。
不要继承 Ascend 的平台和卸载设置；使用新 shell 和对应的官方 CUDA 容器。

```bash
env -u VLLM_FL_PLATFORM -u PYTHONPATH -u LD_PRELOAD \
  VLLM_PLUGINS=fl,flagos_compressor VLLM_USE_V2_MODEL_RUNNER=1 \
  USE_FLAGGEMS=0 USE_FLAGTUNE=0 GEMS_VENDOR=nvidia \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  FLAGOS_COMPRESSOR_AUDIT_DIR="$DS_REPORTS/audit" \
  vllm serve "$DS_MODEL" \
  --served-model-name deepseek-candidate --host 127.0.0.1 --port 20702 \
  --dtype bfloat16 --tensor-parallel-size 8 \
  --max-model-len 4096 --max-num-seqs 4 --max-num-batched-tokens 4096 \
  --kv-cache-memory-bytes 4294967296 --gpu-memory-utilization 0.9 \
  --enforce-eager --generation-config vllm \
  --no-enable-chunked-prefill --no-async-scheduling --no-enable-prefix-caching \
  --hf-overrides '{"architectures":["CompressorDeepseekV4CUDAForCausalLM"]}' \
  --quantization flagos_compressor_cuda \
  --kernel-config '{"linear_backend":"marlin","moe_backend":"marlin"}' \
  > "$DS_REPORTS/serve.log" 2>&1 &
DS_API_PID=$!
```

## 固定 smoke 和配对精度

模型加载后先确认 `/health` 成功，再执行量化服务的 12 请求固定 smoke。
必须使用服务所在容器内的 Python 和上述 API PID。以下为 NPU 命令；CUDA 改用
该镜像的 `python` 和 `--platform cuda`，其余固定输入相同。

```bash
curl --fail http://127.0.0.1:20702/health && \
/flagos/bin/python scripts/run_smoke.py run \
  --url http://127.0.0.1:20702 --model deepseek-candidate \
  --model-dir "$DS_MODEL" \
  --inputs examples/smoke-inputs/deepseek-v4-flash-inputs.json \
  --audit-dir "$DS_REPORTS/audit" --server-log "$DS_REPORTS/serve.log" \
  --api-pid "$DS_API_PID" --tp 8 --platform npu --output "$DS_REPORTS/fixed-smoke"
```

输入文件绑定本轮产物的 tokenizer；其他产物若不匹配，不能绕过检查。
成功加载或部分请求完成不算 smoke 通过。原始 FL 与适配包的实际安装文件、设备归属、
服务参数及日志仍须一起留档；上面的命令本身不会生成这些安装和设备证明。

BF16 对照保留同一平台架构、插件、TP、上下文、KV cache、执行和卸载设置，使用独立
模型路径、端口、名称与审计目录，并删除 `--quantization`；CUDA BF16 还删除
`--kernel-config`。BF16 不经过量化服务的 packed 权重 smoke 检查，使用配套基线控制器
中的生成检查及 BF16 审计。不能给 BF16 虚填低比特执行记录。

量化 smoke 通过后，使用 `scripts/evaluate_choices.py` 运行冻结的完整 MMLU，保存
逐题 journal、`run-config` 和 `execution-profile`。BF16 和量化结果必须来自同驱动、
匹配核心执行条件；完整配对后再结合模块敏感度、保留理由及实际文件字节审核混合方案。
本轮 DeepSeek BF16 由提供的 FP4/FP8 权重转换，不能称为原始训练 BF16。
