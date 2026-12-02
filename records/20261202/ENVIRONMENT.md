> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，逐句数据、预测、权重与完整审计输入未提交，详见 [记录说明](../README.md)。

# Review supplement execution environment

Reuse `python` and the existing pinned stack in `environment_spec.json`; no package installation or rebuild is planned. Model `<LOCAL_MODEL_DIR>/Llama-3.2-1B` and old numerical path are unchanged. Formal training batch8, evaluation batch256, BF16 base / FP32 adapters, TF32 disabled. GPU access needs approved host execution because the sandbox cannot access the driver.

User permits GPUs0–3, including busy cards and co-located workers if current free VRAM covers measured peak plus margin. Never terminate external processes. Use independent job output paths. SVD formal construction is FP32 on CUDA; no silent CPU fallback. Actual per-stage memory/throughput limits will be frozen from R202.

From `<REPOSITORY_ROOT>`, execute the following witness verbatim under host execution. It allocates only small seeded matrices and prints versions/device identities; it does not train or evaluate models.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -c 'import json,sys,torch,transformers,peft; torch.set_float32_matmul_precision("highest"); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; result={"python":sys.version.split()[0],"torch":torch.__version__,"transformers":transformers.__version__,"peft":peft.__version__,"gpus":[]}; assert torch.cuda.device_count()==4; [(torch.manual_seed(20261202), result["gpus"].append({"device":i,"name":torch.cuda.get_device_name(i),"sum":float((torch.randn(8,8,device="cuda:"+str(i)) @ torch.ones(8,8,device="cuda:"+str(i))).sum())})) for i in range(4)]; print("WITNESS",json.dumps(result))'
```

R200–R202 prepare and validate the new campaign; R203 is the formal protocol/code freeze. A documented witness is not a declaration that model training, full-size SVD, or the campaign is complete. All new outputs live under `artifacts/review_supplement_20261202_v1/` and old campaign artifacts remain unchanged.
