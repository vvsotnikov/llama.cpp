# Speculative Decoding

llama.cpp supports speculative decoding, a technique that can significantly accelerate token generation by predicting multiple tokens ahead of the main model.

[Speculative decoding](https://en.wikipedia.org/wiki/Transformer_(deep_learning)#Speculative_decoding) leverages the fact that computing n tokens in a batch (as in prompt processing) is more efficient than computing n sequentially (as in response generation). By generating draft tokens quickly and then verifying them with the target model in a single batch, this approach can achieve substantial speedups when the draft predictions are frequently correct.

## Implementations

The `llama-server` application supports several implementations of speculative decoding. An implementation with draft model can be mixed with an implementation without draft model.

### Draft Model (`draft`)

A much smaller model (called the _draft model_) generates drafts.
A draft model is the most used approach in speculative decoding.

### EAGLE-3 (`draft-eagle3`)

EAGLE-3 uses a small draft model that reads the target model's hidden states to predict the next tokens, so it
reaches higher acceptance than a standalone draft model of the same size. The draft is a one-layer transformer
trained for a specific target model; it shares the target model's tokenizer and, optionally, uses a reduced draft
vocabulary with its own `lm_head`, which is mapped back using a `d2t` table.

Convert the EAGLE-3 checkpoint with `--target-model-dir` so it inherits the target's tokenizer and the layer
indices to read. Both the SpecForge `LlamaForCausalLMEagle3` and the vLLM/AngelSlim `Eagle3LlamaForCausalLM`
checkpoint formats are supported (for example [`AngelSlim/Qwen3-4B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3)
for `Qwen/Qwen3-4B`):

```bash
python convert_hf_to_gguf.py AngelSlim/Qwen3-4B_eagle3 \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-eagle3.gguf

llama-server -m Qwen3-4B.gguf -md Qwen3-4B-eagle3.gguf --spec-type draft-eagle3
```

Supported EAGLE-3 draft models include:

- [yuhuili/EAGLE3-LLaMA3.1-Instruct-8B](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.1-Instruct-8B)
- [yuhuili/EAGLE3-LLaMA3.3-Instruct-70B](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.3-Instruct-70B)
- [RedHatAI/gemma-4-31B-it-speculator.eagle3](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.eagle3)
- [RedHatAI/gemma-4-26B-A4B-it-speculator.eagle3](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-speculator.eagle3)
- [Tengyunw/qwen3_8b_eagle3](https://huggingface.co/Tengyunw/qwen3_8b_eagle3)
- [Tengyunw/qwen3_30b_moe_eagle3](https://huggingface.co/Tengyunw/qwen3_30b_moe_eagle3)
- [AngelSlim/Qwen3-1.7B_eagle3](https://huggingface.co/AngelSlim/Qwen3-1.7B_eagle3)
- [AngelSlim/Qwen3-4B_eagle3](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3)
- [AngelSlim/Qwen3-8B_eagle3](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3)
- [AngelSlim/Qwen3-14B_eagle3](https://huggingface.co/AngelSlim/Qwen3-14B_eagle3)
- [AngelSlim/Qwen3-32B_eagle3](https://huggingface.co/AngelSlim/Qwen3-32B_eagle3)
- [AngelSlim/Qwen3-a3B_eagle3](https://huggingface.co/AngelSlim/Qwen3-a3B_eagle3)
- [RedHatAI/gpt-oss-20b-speculator.eagle3](https://huggingface.co/RedHatAI/gpt-oss-20b-speculator.eagle3)
- [lmsys/EAGLE3-gpt-oss-120b-bf16](https://huggingface.co/lmsys/EAGLE3-gpt-oss-120b-bf16)
- [nvidia/gpt-oss-120b-Eagle3-long-context](https://huggingface.co/nvidia/gpt-oss-120b-Eagle3-long-context)

For the full and up-to-date list of supported models, see #18039.

### DFlash (`draft-dflash`)

DFlash produces an entire block of draft tokens in a single forward pass (block diffusion) and
injects the target model's hidden states into the draft model's attention, instead of drafting one
token at a time. This keeps the draft model small while making drafting GPU-friendly. Unlike EAGLE-3
(a single-layer autoregressive draft), the DFlash draft uses several transformer layers but emits a
whole block per draft step.

The draft is a small block-diffusion model trained for a specific target (for example
`z-lab/Qwen3-4B-DFlash` for `Qwen/Qwen3-4B`). Convert it with `--target-model-dir` so it inherits the
target's tokenizer and token embeddings:

```bash
python convert_hf_to_gguf.py z-lab/Qwen3-4B-DFlash \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-DFlash.gguf

llama-server -m Qwen3-4B.gguf -md Qwen3-4B-DFlash.gguf \
    --spec-type draft-dflash --spec-draft-n-max 15 -fa on --jinja
```

`--spec-draft-n-max` is clamped to the draft model's trained block size.

DFlash2, DSpark and LiliCorr drafts are DFlash backbones with a head on the block, and the head is read from the draft model.
`draft-dflash` runs each of them with the driver of its head.
The other spec types must match the head of the draft model: `draft-dspark` needs the Markov head, `draft-dflash2` the candidate selector and `draft-lilicorr` the candidate scorer. On a mismatch, speculative decoding is not initialized.
Without `--spec-type`, the type is detected from the draft model.

See:

- #22105

### DFlash2 (`draft-dflash2`)

[DFlash2](https://inco.ai/blog/dflash2/) adds a local convolution to the DFlash layers and a _candidate selector_ on the block.

DFlash2 drafts convert like DFlash drafts, with `--target-model-dir`:

```bash
python convert_hf_to_gguf.py <dflash2-draft-dir> \
    --target-model-dir <target-model-dir> --outtype bf16 --outfile DFlash2.gguf

llama-server -m target.gguf -md DFlash2.gguf \
    --spec-type draft-dflash2 --spec-draft-n-max 7 -fa on --jinja
```

`--spec-draft-p-min P` truncates the draft at the first step whose selector probability falls below `P`.

With `--spec-draft-sampling probabilistic`, the draft samples the path at the request's temperature
and the target verifies it by rejection sampling.

See:

- #27816, #30663

### DSpark (`draft-dspark`)

[DSpark](https://arxiv.org/pdf/2607.05147) extends DFlash with a semi-autoregressive _Markov head_: the draft still emits a whole
block per forward pass, but each block position's logits are biased by a low-rank term keyed on
the previous token, chained in-graph across the block. This keeps drafting at one decode per
block while recovering some of the left-to-right signal that pure block diffusion loses.

The draft is a small DeepSpec checkpoint trained for a specific target (for example
[`deepseek-ai/dspark_qwen3_4b_block7`](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7)
for `Qwen/Qwen3-4B`). Convert it with `--target-model-dir` so it inherits the target's tokenizer
and token embeddings:

```bash
python convert_hf_to_gguf.py deepseek-ai/dspark_qwen3_4b_block7 \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-DSpark.gguf

llama-server -m Qwen3-4B.gguf -md Qwen3-4B-DSpark.gguf \
    --spec-type draft-dspark --spec-draft-n-max 7 -fa on --jinja
```

`--spec-draft-n-max` is clamped to the draft model's trained block size.

`--spec-draft-p-min P` truncates each drafted block at the first position whose predicted
acceptance (from the draft's confidence head) falls below `P` (default 0 = disabled).
Values above 0 require a draft with a confidence head.

Inkling 2 ships its DSpark drafter as `mtp.safetensors` in the model directory. Export it from a local
checkpoint with `--dspark`; the converter also reads the target's lm head and embedding norm from there:

```bash
python convert_hf_to_gguf.py /path/to/Inkling-2-Mini --dspark --outtype bf16 --outfile Inkling-2-Mini-DSpark.gguf

llama-server -m Inkling-2-Mini.gguf -md Inkling-2-Mini-DSpark.gguf \
    --spec-type draft-dspark --spec-draft-n-max 3 -fa on --jinja
```

The Inkling 2 drafter supports `--spec-draft-sampling probabilistic`:
at a positive request temperature, each drawn token conditions the next one, and the target verifies the draft by
rejection sampling.

Currently only drafts with a Qwen3 backbone are supported; support for other backbones
(e.g. Gemma4) is planned.

DSpark drafts exported in the [speculators](https://github.com/vllm-project/speculators) format
(for example [`RedHatAI/gemma-4-31B-it-speculator.dspark`](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dspark))
convert the same way.

See:

- #25173

### LiliCorr (`draft-lilicorr`)

[LiliCorr](https://arxiv.org/pdf/2608.20530) puts a _candidate scorer_ on the DFlash block: a small transformer over the top-k candidates
of each block position, conditioned on the target's hidden state at the last position, scores the paths through the block like the DFlash2 selector.

LiliCorr drafts (`LiLiCorrDraftModel`) convert with `--target-model-dir`:

```bash
python convert_hf_to_gguf.py <lilicorr-draft-dir> \
    --target-model-dir <target-model-dir> --outtype bf16 --outfile LiliCorr.gguf

llama-server -m target.gguf -md LiliCorr.gguf --spec-type draft-lilicorr -fa on --jinja
```

`--spec-draft-p-min P` truncates the draft at the first step whose scorer probability falls below `P`.

See:

- #30506

### n-gram Cache (`ngram-cache`)

An n-gram is a sequence of n tokens. The n-gram cache implementation maintains statistics about short n-gram sequences.
A draft is computed using probabilities derived from these statistics. External statistics can also be loaded from files for improved accuracy.

See:

- #5479, #6828, #6848

### n-gram Map (`ngram-simple`, `ngram-map-*`)

These implementations search the token history for patterns and use matching sequences as draft candidates.
They require no additional model but rely on patterns that have already appeared in the generated text.
An example to use this approach can be the rewriting of source code by a LLM.

#### n-gram Map (`ngram-simple`)

This implementation looks for the last n-gram in history that matches the current n-gram and creates a draft using the m tokens following the matched n-gram. It is the simplest self-speculative approach with minimal overhead.

```
llama-server [...] --spec-type ngram-simple --spec-draft-n-max 64
```

#### n-gram Map Key (`ngram-map-k`)

This implementation looks for the current n-gram of size n (called the _key_) in the token history. If the key n-gram is followed by the same m tokens (called the _mgram_) multiple times, it creates a draft using these m tokens. This approach requires a minimum number of occurrences (argument `--spec-ngram-map-k-min-hits`, default is 1) before generating drafts.

The number of accepted tokens is stored for each used n-gram.

**Example:**
```
llama-server [...] --spec-type ngram-map-k --spec-draft-n-max 64
```

#### n-gram Map Key-4-Values (`ngram-map-k4v`)

This experimental implementation looks for the current n-gram of size n (called the _key_) in the token history. For each key, up to four _values_ (n-grams of size m, called _mgrams_) are tracked. An internal statistic counts the occurrences of each mgram after the key n-gram. If one mgram is significantly more frequent than the others, it is used as the draft.

The number of accepted tokens is stored for each used n-gram.

**Example:** Server options to be used if there are a lot of longer repetitions.
```
llama-server [...] --spec-type ngram-map-k4v --spec-ngram-map-k4v-size-n 8 --spec-ngram-map-k4v-size-m 8 --spec-ngram-map-k4v-min-hits 2 --spec-draft-n-max 64
```

### n-gram Mod (`ngram-mod`)

Add basic ngram hasher for speculative decoding:

- For each ngram, compute a hash using LCG
- For each computed hash, store the next token
- During speculation, iteratively compute the rolling hash of the last n tokens and pick the next token from the storage

Some characteristics:

- Lightweight (~16 MB)
- Constant memory and complexity
- Can generate variable draft lengths (i.e. m is not fixed)

Currently, a single hash pool is shared across all server slots, so different requests can benefit from each other.

**Sample usage:**

```
# notes:
# - small `n` are not recommended
# - MoEs require long drafts
# - dense models: can reduce `--spec-ngram-mod-n-min` and `--spec-ngram-mod-n-max`

llama-server ... --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64
```

Applications:

- Iterating over a block of text/code (e.g. in [llama.vim](https://github.com/ggml-org/llama.vim))
- Reasoning models (when they have to repeat their thinking in the final answer)
- Summarization

Example Video:

- See #19164

### Differences between ngram-simple, ngram-map and ngram-mod

- ngram-simple looks for a previous matching n-gram and inserts the following m-gram.
- ngram-map-k looks for a previous matching n-gram and inserts the following m-gram but uses an internal hash-map of n-grams in the current context window.
- ngram-mod uses a hash pool which is shared across all server slots. The hash pool is a map from n-gram hash to the next token (not the next m-gram as in ngram-map).

## Command-Line Options

If a draft model is combined with a draftless decoding the draftless decoding has higher precedence.

### Backend Sampling

Use `--backend-sampling` to run supported target-model samplers on the model backend. Draft-model sampling uses the backend by default and can be controlled with `--spec-draft-backend-sampling` and `--no-spec-draft-backend-sampling`.

Unsupported samplers and device layouts fall back to CPU sampling. Tensor split mode does not support backend sampling. A fixed seed produces repeatable random draws, but stochastic CPU and backend sampling can still select different tokens because floating-point operations can differ between implementations and devices. Use greedy sampling when exact output matching is required.

### Synthetic Acceptance

`llama-server` and `llama-cli` can replace normal speculative verification with synthetic decisions for benchmarking. The generated output is not valid model output because accepted draft tokens do not have to match the target model.

Use exactly one of these options:

- `--spec-synth-rates P0,P1,...` sets unconditional per-position acceptance probabilities. Entry `i` is the probability that the first `i+1` draft tokens are all accepted. The number of entries must match the effective maximum draft length. Values must be finite, within `[0, 1]`, and monotonically non-increasing.
- `--spec-synth-len L` sets the target mean acceptance length, including the target token. For `K` maximum draft tokens, `L` must be within `[1, K+1]`. The server finds a constant conditional probability `p` such that `p + p^2 + ... + p^K = L - 1`, then uses unconditional rates `[p, p^2, ..., p^K]`.

### General Speculative Parameters

```
--spec-type [none|draft-simple|draft-eagle3|draft-dflash|draft-dflash2|draft-dspark|draft-lilicorr|draft-mtp|ngram-cache|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod]
                                        comma-separated list of types of speculative decoding to use
                                        (default: none)
                                        (env: LLAMA_ARG_SPEC_TYPE)
--spec-default                          use default speculative decoding config
                                        (enables ngram-mod)
```

### Draft Model Parameters

```
--spec-draft-model, -md, --model-draft  FNAME
                                        draft model for speculative decoding (default: unused)
                                        (env: LLAMA_ARG_SPEC_DRAFT_MODEL)
--spec-draft-hf, -hfd, -hfrd, --hf-repo-draft  <user>/<model>[:quant]
                                        HuggingFace repository for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_HF_REPO)
--spec-draft-n-max                      N
                                        number of tokens to draft for speculative decoding (default: 3)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MAX)
--spec-draft-n-min                      N
                                        minimum number of draft tokens to use for speculative decoding (default: 0)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MIN)
--spec-draft-n-ubatch                   N
                                        physical maximum batch size of the draft context, use a smaller value to spare VRAM (default: 0 - same as --n-ubatch)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_UBATCH)
--spec-draft-p-split, --draft-p-split   P
                                        speculative decoding split probability (default: 0.10)
                                        (env: LLAMA_ARG_SPEC_DRAFT_P_SPLIT)
--spec-draft-p-min, --draft-p-min       P
                                        minimum speculative decoding probability (greedy) (default: 0.00)
                                        (env: LLAMA_ARG_SPEC_DRAFT_P_MIN)
--spec-draft-ngl, -ngld, --gpu-layers-draft, --n-gpu-layers-draft  N
                                        max. number of draft model layers to store in VRAM, either an exact number, 'auto', or 'all' (default: auto)
                                        (env: LLAMA_ARG_N_GPU_LAYERS_DRAFT)
--spec-draft-device, -devd, --device-draft  <dev1,dev2,..>
                                        comma-separated list of devices to use for offloading the draft model
                                        (use --list-devices to see available devices)
```

### Draft Model CPU Scheduling Parameters

```
--spec-draft-threads, -td, --threads-draft  N
                                        number of CPU threads to use during generation
--spec-draft-threads-batch, -tbd, --threads-batch-draft  N
                                        number of threads to use during batch and prompt processing (default: same as --threads-draft)
--spec-draft-cpu-mask, -Cd, --cpu-mask-draft  M
                                        Draft model CPU affinity mask. Complements cpu-range-draft
--spec-draft-cpu-range, -Crd, --cpu-range-draft  lo-hi
                                        Ranges of CPUs for affinity. Complements --cpu-mask-draft
--spec-draft-cpu-strict, --cpu-strict-draft  <0|1>
                                        Use strict CPU placement for draft model (default: same as --cpu-strict)
--spec-draft-prio, --prio-draft  N
                                        set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime
--spec-draft-poll, --poll-draft  <0|1>
                                        Use polling to wait for draft model work (default: same as --poll)
--spec-draft-cpu-mask-batch, -Cbd, --cpu-mask-batch-draft  M
                                        Draft model CPU affinity mask for batch. Complements cpu-range-batch-draft
--spec-draft-cpu-range-batch, -Crbd, --cpu-range-batch-draft  lo-hi
                                        Ranges of CPUs for affinity for batch. Complements --cpu-mask-batch-draft
--spec-draft-cpu-strict-batch, --cpu-strict-batch-draft  <0|1>
                                        Use strict CPU placement for draft model batch (default: --cpu-strict-draft)
--spec-draft-prio-batch, --prio-batch-draft  N
                                        set draft process/thread priority for batch : 0-normal, 1-medium, 2-high, 3-realtime
--spec-draft-poll-batch, --poll-batch-draft  <0|1>
                                        Use polling to wait for draft model work for batch (default: --poll-draft)
```

### Draft Model KV Cache and Tensor Override Parameters

```
--spec-draft-type-k, -ctkd, --cache-type-k-draft  TYPE
                                        KV cache data type for K for the draft model
                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
                                        (env: LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K)
--spec-draft-type-v, -ctvd, --cache-type-v-draft  TYPE
                                        KV cache data type for V for the draft model
                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
                                        (env: LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V)
--spec-draft-override-tensor, -otd, --override-tensor-draft  <tensor name pattern>=<buffer type>,...
                                        override tensor buffer type for draft model
--spec-draft-cpu-moe, -cmoed, --cpu-moe-draft
                                        keep all Mixture of Experts (MoE) weights in the CPU for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_CPU_MOE)
--spec-draft-n-cpu-moe, --spec-draft-ncmoe, -ncmoed, --n-cpu-moe-draft  N
                                        keep the MoE weights of the first N layers in the CPU for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_CPU_MOE)
```

### n-gram Mod Parameters

```
--spec-ngram-mod-n-match                N
                                        ngram-mod lookup length (default: 24)
--spec-ngram-mod-n-min                  N
                                        minimum number of ngram tokens to use for ngram-based speculative decoding (default: 48)
--spec-ngram-mod-n-max                  N
                                        maximum number of ngram tokens to use for ngram-based speculative decoding (default: 64)
```

### n-gram Simple Parameters

```
--spec-ngram-simple-size-n              N
                                        ngram size N for ngram-simple speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-simple-size-m              N
                                        ngram size M for ngram-simple speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-simple-min-hits            N
                                        minimum hits for ngram-simple speculative decoding (default: 1)
```

### n-gram Map Key Parameters

```
--spec-ngram-map-k-size-n               N
                                        ngram size N for ngram-map-k speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-map-k-size-m               N
                                        ngram size M for ngram-map-k speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-map-k-min-hits             N
                                        minimum hits for ngram-map-k speculative decoding (default: 1)
```

### n-gram Map Key-4-Values Parameters

```
--spec-ngram-map-k4v-size-n             N
                                        ngram size N for ngram-map-k4v speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-map-k4v-size-m             N
                                        ngram size M for ngram-map-k4v speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-map-k4v-min-hits           N
                                        minimum hits for ngram-map-k4v speculative decoding (default: 1)
```

### `--spec-type TYPE`

Specifies a comma-separated list of speculative decoding types to use.

| Type | Description |
|------|-------------|
| `none` | No speculative decoding (default) |
| `draft-simple` | Use a simple draft model for speculation |
| `draft-eagle3` | Use an EAGLE-3 draft model that reads the target's hidden states |
| `draft-dflash` | Use a DFlash block-diffusion draft model that emits a block per step (also DFlash2, DSpark and LiliCorr drafts, resolved from the model) |
| `draft-dflash2` | Use a DFlash2 draft model (DFlash + local convolution + candidate selector) |
| `draft-dspark` | Use a DSpark draft model (DFlash backbone + semi-autoregressive Markov head) |
| `draft-lilicorr` | Use a LiliCorr draft model (DFlash + candidate scorer conditioned on the target's hidden state) |
| `draft-mtp` | Use Multi Token Prediction (MTP) heads from the main model |
| `ngram-cache` | Use n-gram cache lookup |
| `ngram-simple` | Use simple n-gram pattern matching |
| `ngram-map-k` | Use n-gram pattern matching with n-gram-keys |
| `ngram-map-k4v` | Use n-gram pattern matching with n-gram-keys and up to four m-gram values (experimental) |
| `ngram-mod` | Use basic ngram hasher for speculative decoding with shared pool |

**Example:** Server-instance used to refactor source code.
```bash
./llama-server [...] --spec-type ngram-simple
```

**Example:** Multiple speculative implementations.
```bash
./llama-server [...] --spec-type ngram-mod,ngram-map-k4v
```

### `--spec-ngram-*-size-n N`

Sets the size N of the lookup n-gram for n-gram map based speculative decoding.
The n-gram size N determines how many tokens in a row to look back when searching for matching patterns.

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-size-n` for `ngram-simple`
- `--spec-ngram-map-k-size-n` for `ngram-map-k`
- `--spec-ngram-map-k4v-size-n` for `ngram-map-k4v`
- `--spec-ngram-mod-n-match` for `ngram-mod`

### `--spec-ngram-*-size-m M`

Sets the size M of the draft m-gram for n-gram map based speculative decoding.
The m-gram size determines how many tokens to draft when a match is found.
Larger values can provide more speedup but may reduce acceptance rate.

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-size-m` for `ngram-simple`
- `--spec-ngram-map-k-size-m` for `ngram-map-k`
- `--spec-ngram-map-k4v-size-m` for `ngram-map-k4v`

### `--spec-ngram-*-min-hits H`

This option defines how often a key has to appear in the token history to be used as a draft (default is 1).

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-min-hits` for `ngram-simple`
- `--spec-ngram-map-k-min-hits` for `ngram-map-k`
- `--spec-ngram-map-k4v-min-hits` for `ngram-map-k4v`

## Experimental CUDA cumulative first-router verification

The CUDA backend exposes a device-selected verification plan for a resident
256-expert router with eight routes per row and up to eight offered rows.
The fused first top-k kernel records the winning expert IDs in a warp-local
bitset for each offered row. The deciding warp reads those masks from shared
memory, takes the union for each ordered prefix and counts the IDs outside
the anchor's set. It tail-launches the native CUDA
suffix compiled for the longest prefix within budget. The selected suffix starts
after the router and may include the first routed and shared experts, attention,
recurrent state and the vocabulary head. The parent launch's completion
includes the selected suffix.

The entry points and ownership contract are in
[`ggml-cuda-router.h`](../ggml/include/ggml-cuda-router.h). A caller builds the
boundary and each suffix against stable input, output and cache storage, then
uploads the variants once. At inference it sets the device-visible budget
before submitting the parent and consumes the retained count at completion.
The graph owner must invalidate the plan if addresses, launch shapes, KV layout
or draft-feature outputs change. Each in-flight request needs exclusive
workspace and a result word. The single-slot server keeps the uploaded variants
for each offered width and uses ordinary verification on unsupported layouts.

On Apple GPUs, the Metal backend records the ordinary GGML kernels for the
same boundary and physical suffix widths into an indirect command buffer. The
first router writes the selected range and sparse-attention inputs on the GPU.
One submission executes the boundary and that range. The server reads the
width when it consumes the logits. The first use of a geometry constructs the
indirect commands. Native and indirect kernels bind the same mapped weight
views, with offsets representable by indirect commands. Include plan construction
when measuring short requests. Enable
device verification through the server environment before loading the model.

For a single warm Qwen4 sequence, the optional
`ggml_cuda_router_plan_create_qsa` procedure lets the suffixes share the
offered-width sparse-attention inputs. The caller supplies four-member pools,
their FP16 visibility masks, the cache sentinel, the safe padding cell and the
allocated new-pool row count at each width. In the first router, the deciding
warp repacks the position planes and replaces omitted pool members and
representatives with the native padding values. Keeping the full offer takes
the existing inputs directly. Regenerate the wide inputs for each new offer
and check that all suffixes share the same padded pool count and KV extent.
Use ordinary verification while an offer straddles layouts. Rebuild when graph
shapes, cache storage or input addresses change. The optional
`ggml_cuda_router_launch` procedure submits the plan on the context's CUDA
backend stream, ordering it with native input uploads and output reads.

With a CUDA device, CUDA toolkit 12.8 or later and CUDA graphs enabled, run:

```sh
cmake -S . -B build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build --target ggml-cuda test-cuda-router-prefix
ctest --test-dir build -R '^test-cuda-router-prefix$' --output-on-failure
```

The test captures the native GGML router and runs a single uploaded plan with
several budgets. It checks reused experts across nonadjacent rows, the original
router weights, and a distinct write witness for each possible suffix.
For online calibration, the first router can also report the cumulative union
for every candidate prefix. Its existing result word holds the number of new
experts added by each proposal in successive four-bit fields. The first
prefix exceeding its bound fixes the retained width for the rest of the pass.
A separate result bit tells the caller when the call prepared new graphs.
The CUDA test checks these counts against independently constructed expert sets.

## Experimental Qwen4 live first-router cutoff

The single-slot server runs the offered rows through the first target MoE router
once. In device modes the router chooses the physical width and continues before
the first expert in the same GPU submission. The synchronous reference reads
the expert IDs on the host. Both paths use the original routing weights and
recurrent inputs. The retained row count includes the anchor. When a cut discards a
proposal's input row, the sampler can still check that proposal with its parent's logits
and draft probability. The resulting token becomes the next anchor.

For the longest-prefix mode, the server prices each physical width separately.
Random width assignments measure the cost of the cumulative union of additional
experts. The server combines that price with the observed acceptance at each
draft position. When a cut depends on a later proposal and the target accepts
through the cut, the next verification reuses the remaining tokens and their
original proposal distributions. A rejection invalidates the remaining tail.

Set `LLAMA_SPEC_ROUTER_LIVE` on a server with `-np 1` and `--spec-type draft-mtp` or
`--spec-type draft-dflash2`. Leave it unset for native verification.

| Value | Behavior |
|---|---|
| `device=N` | Counts the cumulative union beyond the anchor on the GPU and tail-launches the longest affordable prefix. A fixed budget can be checked against `cumulative=N` using the same sampler and input. |
| `device-budget` | Holds the real draft horizon fixed. After drafting, learns a cumulative expert budget from the observed committed tokens and elapsed cycle time. Budgets giving the same physical prefix share an observation. |
| `device-budget-single` | Uses the same exploration distribution, graph and timing, and credits only the selected integer budget. |
| `device-anchor-longest` | Calibrates on this device and occupied KV bucket. At the first target router, chooses the longest prefix whose expected extra committed tokens cover its estimated cost over the anchor alone. Later widths can still qualify after an earlier width exceeds its budget. |
| `device-increment` | Learns the difference in elapsed cycle time between adjacent physical widths on this device. Both widths are priced against the candidate's cumulative expert union beyond the anchor. |
| `device-increment-imputed` | Fits the same incremental cost, acceptance and dispatch overhead. For serving decisions it substitutes the confidence-conditioned mean cumulative union at each prefix. |
| `device-increment-confidence` | Uses the same online width calibration and acceptance estimates and treats incremental time as independent of the union. |
| `device-auto` | Tunes native proposal lengths and cumulative budgets from committed tokens per elapsed cycle on this device. |
| `device-value` | Measures target time by physical width and the cost per additional expert from within-width timing variation. At each candidate row the first router compares the cumulative extra experts with the fitted value of this prefix over the anchor. It stops at the first excess. A later proposal can never reopen a closed prefix. |
| `device-fast` | Uses the same value score. If a width wins for every feasible expert union, submits that physical width directly using native verification. Exploration and ambiguous decisions still use the first router. |
| `device-extend` | Compares the expected value of each cumulative prefix to the preceding affordable prefix. It stops when the predicted cost of extending outweighs the expected gain. Applies the same native bypass as `device-fast`. |
| `device-extend-confidence` | Uses the same extension rule with the coefficient for expert cost fixed at zero. |
| `device-fast-confidence` | Runs the same direct-dispatch control using draft confidence alone. |
| `joint-value` | Learns the real proposal depth before drafting. For each depth, native execution competes with the value policy using time from drafting through commit. The controller conditions its estimates on the last observable first-proposal match. |
| `joint-confidence` | Uses the same depth and native-arm search with confidence-only width decisions. |
| `joint-native` | Searches real native draft depths using the same acceptance history. |
| `device-confidence` | Uses the same online learner, exploration and physical dispatch with the expert cost coefficient set to zero. |
| `auto-width` | Learns among native draft lengths, marginal cutoffs, and route-independent retained widths. A native arm chooses its proposal length before drafting and bypasses the split. |
| `auto-native` | Tunes only native proposal lengths before drafting. It uses the same reward and exploration policy as the joint learner. |
| `auto` | Keeps the configured draft horizon. Learns among native full verification, marginal cutoffs and route-independent retained widths. |
| `cumulative=N` | Synchronous reference. Counts distinct first-layer experts in the whole prefix in excess of the anchor. Accepts equality and stops before the first prefix exceeding N. N may exceed the per-token top-k. |
| `marginal=N` | Retains the anchor, then stops before the first row introducing more than N previously unseen first-layer routed experts in this block. |
| `rows=N` | Uses the same stage and retains up to N rows independent of routing. A full-block cap measures the cost of the boundary. |
| `replay` | Takes successive row caps from the whitespace-separated positive integers in `LLAMA_SPEC_ROUTER_WIDTH_FILE`, cycling at EOF. Use a shuffled or rotated donor sequence to measure the value of the routing signal. |

The increment modes learn during generation. Each occupied-KV power-of-two bucket and
pre-draft horizon has its own cost and acceptance estimates. Calibration assigns the
full horizon half the time and otherwise draws a shorter physical width uniformly.
The assignment is clipped when drafting ends early. One trial in every four draws
of a width uses ordinary verification. Routed trials measure the cumulative expert
union at every prefix and run only the assigned suffix. The tuner compares native
and routed target timings at the same width to price the consultation.

Complete offers supply adjacent-width timing samples. Graph preparation is excluded
from fitting. Warmup targets 16 usable samples per row in the horizon, with at most
32 attempts per row. Subsequent offers explore with probability 1/16. The setup and
exploration costs are part of serving latency.

For each proposal the tuner estimates acceptance from its position and sampled
probability. It compares expected tokens gained with the incremental cycle time at
that prefix's cumulative union. Calibration also estimates whether observing the
actual count can repay its share of the consultation cost. If the physical width is
already determined, the server submits it to the native verifier directly.

The value and confidence modes learn separately for each 256 occupied positions
and offered width. They observe acceptance only through the first rejection or
last checked draft. They explore each width three times and revisit an
under-sampled width every 32 cycles. A narrow or unsupported offer can use the
native verifier. Graph construction on a first encounter costs time.

For a hard cumulative budget on CUDA, each proposed row can add at most the
router's top-k expert count. At a seven-row offer with top-k eight and budget
38, the first four proposals are always affordable. Only widths five, six and
seven need executable suffixes. The router still reads the actual expert IDs
to select among those widths. If a later budget can select a missing width,
the runtime adds the newly reachable suffixes before submitting that offer.
The existing parent and suffix executables keep their original addresses.

For per-prefix bounds, CUDA also skips graphs for widths below the earliest
possible stop. Proposal j can add at most j times top-k experts beyond the
anchor, or top-k more than the preceding prefix. For example, a rule that
always admits six proposals and tests the seventh needs suffixes for seven
and eight rows. Later rules can extend that same plan to smaller widths.

On the server, a hard budget covering every possible route in the current
offer uses native verification directly. The bound is the number of proposals
times the number of experts per token. When cycle diagnostics request actual
expert counts, the router executes and records the count even for those offers.

For the fixed-horizon budget learner, the first router returns the retained union
and the union that first exceeds budget in its existing result word. A full
routed offer reports the maximum possible union as the endpoint. The budget
covering that maximum uses the ordinary verifier and has a separate rate.
The learner weights each observation by the inverse probability of selecting
any budget in its measured interval. Per occupied KV bucket and actual offer
width, it starts with native measurements, explores uniformly over routed
budgets and native, and then revisits these choices on one in eight cycles.
Measurements that prepare or extend a graph are excluded from the steady-state
fit. Their elapsed time remains part of actual request latency.

The arm-selection learner (`device-auto`, `auto-native`, `auto`, and `auto-width`)
starts fresh at model load. It keeps separate statistics for the occupied
position's power-of-two bucket and block width. Its reward is completed tokens per
wall-clock second from draft preparation through verification, state commit and token processing. It begins with native verification,
explores each arm three times, then continues exploring on one in sixteen choices.
A model or quantization change requires its own observations. Enable
`LLAMA_SPEC_ROUTER_STATS=1` to log each decision and its elapsed time. The learner updates with cycle logging disabled.
`LLAMA_SPEC_ROUTER_RECORD=1` also records the offered token IDs for diagnostic replay.

The continuation requires a supported Qwen4 recurrent first layer, recurrent replay space
for the offered block and a single target sequence. An unavailable boundary uses ordinary
verification. Keep concurrent slots and multi-sequence batches on the native path when
comparing this experiment. Use one router experiment per server.

## Experimental Qwen4 first-router verification budget

Set `LLAMA_SPEC_ROUTER_EXPERT_BUDGET` on `llama-server` to a positive count to enable the experiment.
The default is zero. It applies to a single sequence of proposals for a Qwen4 MoE target with a recurrent
first layer. For example, use a budget of 24 with `--spec-type draft-mtp --spec-draft-n-max 6`, or use
`--spec-type draft-dflash2 -md DRAFT.gguf` with the same maximum.

The target previews the anchor and proposals through its first router using the current recurrent state.
The server counts distinct experts across consecutive rows and retains the prefix through the row that
reaches the budget. Keeping that proposal makes the decision to verify it independent of its own value.
The target then verifies the retained prefix normally. The preview has its own graph and scheduler and
repeats the first layer's prefix. Drafting still incurs the cost of the full proposal block. Unsupported
target shapes and unavailable preview states fall back to the full block.

Compare output tokens per second against speculation off and fixed draft widths on the same inputs.
A budget above the total expert count exercises the preview at full width. For diagnostics, set
`LLAMA_TRACE=1` to log the kept and proposed lengths. `LLAMA_SPEC_ROUTER_TIMING=1` logs draft, preview
and target times in microseconds. `LLAMA_SPEC_ROUTER_TRACE=1` with `-lv 4` reads back each layer's
expert IDs on single-sequence verification batches of up to 32 rows. Layer -1 is the preview.
Expert tracing synchronizes the backend and affects timings.

For the RadixArk Qwen4-35B-A3B DFlash2 draft, this branch also offers
`LLAMA_QWEN4_DFLASH_NEXT_LAYER_MIX=1`. Its target feature at a requested layer is the input produced by
that layer's attention mixer. The default uses the mean of the hyper-connection streams. Compare the
two with the same draft file, seed, sampling policy and verification width. This switch applies to
layer-input feature exports on Qwen4-35B-A3B.

For image prompts the target processes the image normally. The DFlash2 drafter skips image rows
that share one temporal M-RoPE position. Its scalar-position KV cache resumes with the next text
features at their target positions. This permits a forward gap only for feature injection from
an M-RoPE target that has already processed the requested positions.

## Statistics
Each speculative decoding implementation prints statistics.

```
draft acceptance rate = 0.57576 (  171 accepted /   297 generated)
statistics ngram_simple: #calls = 15, #gen drafts = 5, #acc drafts = 5, #gen tokens = 187, #acc tokens = 73
statistics draft: #calls = 10, #gen drafts = 10, #acc drafts = 10, #gen tokens = 110, #acc tokens = 98
```

```
draft acceptance rate = 0.70312 (   90 accepted /   128 generated)
statistics ngram_mod: #calls = 810, #gen drafts = 15, #acc drafts = 15, #gen tokens = 960, #acc tokens = 730, dur(b,g,a) = 0.149, 0.347, 0.005 ms
```

```
statistics ngram_map_k: #calls(b,g,a) = 6 1690 26, #gen drafts = 26, #acc drafts = 26, #gen tokens = 1248, #acc tokens = 968, dur(b,g,a) = 2.234, 1.427, 0.016 ms
```


- `#calls(b,g,a)`: number of calls of begin (new prompt), generation and accumulation of this implementations
- `#gen drafts`: number of drafts generated by this implementation
- `#acc drafts`: number of drafts accepted (partially) by the main model
- `#gen tokens`: number of tokens generated by this implementation (including rejected tokens)
- `#acc tokens`: number of tokens accepted by the main model
- `dur(b,g,a): durations of begin (new prompt), generation and accumulation (process acceptance).

## Benchmarking

To measure the end-to-end effect of speculative decoding (throughput, latency, and draft acceptance) across diverse prompts, see the SPEED-Bench client in [tools/server/bench/speed-bench](../tools/server/bench/speed-bench/README.md).
It runs against a running `llama-server` and can compare a baseline run against a speculative-decoding run.
