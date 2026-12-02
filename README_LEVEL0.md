# Level 0：独立场景 LoRA 原型

这一层实现一条可以逐步替换的基线链路：

```text
raw text
   │
   ├─ frozen base encoder → prompt-free prototype router → scene_id
   │                                             │
   ├─ selected independent LoRA + scene BIO head  │
   │                                             ↓
   └────────────────────────────── external Schema parser → JSON entities
```

Schema 保存在 `configs/schemas/level0_registry.json`，不会拼接进模型输入。数据适配器读取仓库 JSONL 的 `text` 和 `entities` 字段，忽略旧的 `prompt` 和 `target`；也支持 `tokens/ner_tags` 与 ATIS 风格的 `gold` JSON。

先做无网络烟测：

```bash
python -m scfc_lora.smoke_test --train --infer
```

训练真实独立场景适配器（使用本地 HuggingFace TinyBERT 检查点；配置中的 limit 只是初始链路限制）：

```bash
python -m scfc_lora.cli train-suite \
  --config configs/level0_scenes.json \
  --artifact-dir artifacts/level0
```

之后只给原始文本，路由器读取 `router.json`，再加载对应场景的 LoRA 和外部 Schema：

```bash
python -m scfc_lora.cli \
  --model-name huawei-noah/TinyBERT_General_4L_312D \
  --backend hf --local-files-only \
  infer \
  --router artifacts/level0/router.json \
  --text "EU rejects German call to boycott British lamb ."
```

也可以使用本地 LLaMA-3.2-1B 作为判别式 token encoder。LLaMA 的 LoRA 目标层使用 `q_proj/v_proj`，并以 BF16 加载：

```bash
python -m scfc_lora.cli \
  --model-name /home/kanghouyu/models/Llama-3.2-1B \
  --backend hf --local-files-only --torch-dtype bfloat16 \
  infer \
  --router artifacts/level0_llama3_3epoch_bf16_gpu1/router.json \
  --text "EU rejects German call to boycott British lamb ."
```

当前 LLaMA 版本仍使用 BIO 分类头和外部 Schema，不是生成式 JSON 解码；decoder tokenizer 的字符 offset 会在进入训练和评估前清理首尾空白。

`artifacts/<scene>/adapter.pt` 只保存 LoRA 与场景头的可训练参数，基座模型按配置重新加载。该层只打通流程，不产生正式对比实验结果。
