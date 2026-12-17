---
title: Inference Engineering 2027
type: master-document
status: active
tags:
  - inference
  - gpu
  - serving
  - deep-research
  - interviews
  - career
updated: 2026-12-17
---

# Inference Engineering 2027

> [!abstract] What this document is
> One file, one learning path. Everything you need to become competitive for **inference engineer** and **deep-research engineer** roles in 2026-27 - role requirements, interview structure, books, blogs, videos, courses, projects, SOTA papers and ~290 interview questions - arranged in the order you should learn it: **S0 -> S10**.

> [!info] How this document is organized
> Each stage has a **Goal**, the **Resources** for that stage (books, blogs, videos, courses), the **Papers**, the **Projects**, and a **Checkpoint** (including which sections of the question bank in [[#10.2 The question bank]] to drill). Nothing is duplicated: a resource appears once, at the stage where it belongs.

> [!info] Naming rule
> This document deliberately names **no employer, vendor, lab or model provider**. Roles are discussed as role families, loops as loop patterns, resources by project, person, university or generic description. Links point to original sources, so organization names can appear inside URLs only.

> [!info] How it was compiled
> Parallel research passes on 2026-12-17 covering role requirements, interview loops, learning resources and SOTA papers, plus a dedicated question-collection pass across topic-specific question banks. Claims are tagged where it matters: **Official** (published guide/posting), **Aggregator** (self-reported salary data), **Reported** (candidate reports/prep sites), **Modeled** (question banks reconstructed from loops). Where there is no data, this document says so instead of guessing.

---

## The path at a glance

| Stage | Theme | Duration | Where |
|---|---|---|---|
| S0 | Warm-up: systems and math | 2-3 wk | [[#S0 - Warm-up: systems and math]] |
| S1 | Deep-learning foundations | 4-6 wk | [[#S1 - Deep-learning foundations]] |
| S2 | LLM internals | 3-4 wk | [[#S2 - LLM internals]] |
| S3 | GPU and kernel engineering | 6-8 wk | [[#S3 - GPU and kernel engineering]] |
| S4 | ML systems and scaling | 4-6 wk | [[#S4 - ML systems and scaling]] |
| S5 | Distributed systems | 4-6 wk | [[#S5 - Distributed systems]] |
| S6 | Serving engines and systems | 6-8 wk | [[#S6 - Serving engines and systems]] |
| S7 | The optimization stack | 6-8 wk | [[#S7 - The optimization stack]] |
| S8 | Frontier architectures and the research radar | ongoing | [[#S8 - Frontier architectures and the research radar]] |
| S9 | Deep research and agentic search | 4-6 wk | [[#S9 - Deep research and agentic search]] |
| S10 | Interview preparation | 4-6 wk | [[#S10 - Interview preparation]] |

> [!tip] Three tracks
> - **Track A - Inference/serving engineer (12-16 wk):** S0 -> S1 -> S2 -> S3 -> S4 -> S6 -> S10, with S5 skimmed.
> - **Track B - Kernel/GPU performance engineer (10-14 wk):** S0 -> S3 deep -> S6 skim -> S10 kernel sections.
> - **Track C - Deep research / applied research engineer (10-14 wk):** S1 -> S2 -> S4 -> S9 -> S10.
> - **Full path:** S0 through S10 in order.

---

## 0. Orientation: the role, the requirements, the loop

Read this once before starting S0.

### 0.1 Role families

Inference work at the frontier has consolidated into four families, with a parallel family for deep research:

| Family | Typical titles | Core work |
|---|---|---|
| **Serving / infrastructure** | Inference Services, Inference Infrastructure, Model Serving | Distributed serving, routing, autoscaling, KV-cache tiers, reliability, multi-cloud deployment |
| **Performance** | Performance Engineer, Inference Systems, Inference - Performance Optimization | Cross-layer profiling, cost-to-serve modeling, capacity planning, SLO/goodput analysis |
| **Kernels / low-level** | GPU/TPU Kernel Engineer, Kernel Performance, Compilers/Kernels | CUDA/Triton/Pallas kernels, attention variants, MoE, quantization numerics, compilers |
| **Research-adjacent inference** | Research Engineer - Inference, MTS Applied Inference, RL Inference | RL rollout engines, train/inference numerics matching, engine-model co-design, evals |
| **Deep research / search** | Search Engineer, Retrieval Engineer, Research Engineer - Deep Research | Search and retrieval systems, memory/context, agent post-training (tool use, long-horizon planning), evals and synthetic data |

**Member of Technical Staff (MTS)** is a flat title meaning a senior IC without a narrower ladder title; it appears across the industry.

### 0.2 The skill map

| Skill cluster | What "good" looks like | Interview signal |
|---|---|---|
| **Inference physics** | Roofline reasoning, arithmetic intensity, prefill vs decode asymmetry, latency floors from HBM bandwidth | The #1 question family everywhere |
| **KV cache and memory** | Sizing formulas for MHA/GQA/MLA, paged allocation, prefix caching, eviction, offload tiers | "Derive it for a 70B on four GPUs" |
| **Serving engines** | vLLM V1, SGLang, TensorRT-LLM, Dynamo internals: scheduler, executor, KV manager | "Trace a request end to end" |
| **CUDA/Triton kernels** | Attention (FlashAttention family), GEMM tiling, fused ops, MoE grouping, sampling without sorting, Nsight profiling | "Implement X, then optimize it" |
| **Distributed inference** | TP/PP/EP/DP/CP trade-offs, all-reduce/all-to-all bytes, prefill/decode disaggregation, KV transfer (NIXL, RDMA) | "Why PP doesn't cut decode latency at batch 1" |
| **Quantization and numerics** | FP8 E4M3/E5M2, NVFP4/MXFP4, INT4 (GPTQ/AWQ), KV-cache quantization, batch invariance, deterministic logits | "Which tensor gets which precision" |
| **RL inference** | Async rollouts, weight resharding, trainer/inference logprob mismatch, router replay, reward pipelines | "Why do the logprobs differ?" |
| **Search / retrieval** | BM25 vs dense, hybrid fusion, rerankers (cross-encoder, ColBERT), HNSW/IVF/PQ, citation grounding, nDCG/recall | "Design retrieval over billions of docs" |
| **Agentic search** | Multi-hop tool use, deep-research harnesses, MCP, structured outputs with per-field citations, agent evals | "Evaluate a deep-research agent" |
| **Distributed systems** | Queues, backpressure, multi-tenancy, autoscaling, Kubernetes, storage/compute separation | "Design it for 100K req/s" |
| **Hardware sense** | HBM capacity/bandwidth, SM structure, Tensor Cores, TMA, NVLink/InfiniBand numbers per generation | "Which budget caps occupancy" |

### 0.3 What the role requires (synthesis across 2026 postings)

| Requirement | What is asked | How it is verified |
|---|---|---|
| Strong systems programming | C/C++/Python (Rust often a bonus), concurrency, memory management, profiling | Coding + systems rounds, project deep dive |
| GPU/accelerator depth | CUDA/Triton/Pallas, memory hierarchy, roofline, Nsight, kernels, NCCL | Kernel rounds, HW-grounded reasoning |
| Serving-engine fluency | vLLM/SGLang/TensorRT-LLM internals, KV cache, batching, scheduling | Inference deep-dive rounds |
| Distributed systems | Parallelism strategies, networking (NVLink, InfiniBand, RDMA), reliability | Design rounds |
| ML fundamentals | Transformer internals, quantization, speculative decoding, MoE, training/inference interplay | ML knowledge + paper discussion |
| Evidence of impact | Shipped systems, upstream contributions, benchmark reports, kernels | Project presentation |
| Communication | Whiteboard derivations, defensible trade-offs, concise writing | Every round |

Years of experience: entry roles exist, but most inference postings ask 3-8+ years of systems/GPU work; staff+ requires demonstrated cross-team impact.

### 0.4 Loop anatomy

| Stage | What it is | What varies |
|---|---|---|
| Recruiter screen | 15-30 min: background, timeline, leveling | Some start with a hiring-manager call instead |
| Technical screen | 45-60 min: one coding problem, or an applied ML-systems coding task | Some use an online assessment first |
| Take-home / work trial | Kernel optimization under a cycle model, a mini serving task, or a 1-2 day in-person working trial | Some employers skip it; working trials are the whole decision at a few |
| Onsite loop | 4-6 rounds x 45-60 min | See below |
| Committee / team match | Hiring committee, team matching, references | Some require references before offer |
| Offer | Leveling + equity negotiation | Timelines range from one week to three months |

Common onsite round mix: 1-2 coding, 1 systems/low-level coding, 1 inference or ML-system design, 1 domain deep dive (kernels / GPU / compiler / search), 1 project presentation, 1 behavioral/values.

**2026 variations worth preparing for:**
- Some loops officially include an **AI-assisted coding round** where you are expected to use an assistant and are scored on verification and judgment - and often pair it with an AI-free round.
- Some employers run **one-week processes**; others take 2-3 months including committee and matching.
- **Values/mission rounds are real filters**, not formality, at mission-driven organizations.
- Some loops end with **founder/leadership conversations**; some include a **product/craft round**; some give **no feedback at all**.
- Research-flavored loops add a **paper discussion** or talk.

### 0.5 Compensation reality (2026)

> [!warning] How to read comp numbers
> Posted bands are **base salary** for a req that often spans multiple levels; equity can equal or exceed base. Aggregator medians are self-reported total comp across all software engineers, not inference-specific, and startup samples are tiny. Private equity is illiquid and marked at preferred-share prices.

- Posted base bands for inference/kernel roles cluster roughly **$150K-$400K** at serving platforms and chip companies; large frontier labs post **$250K-$850K** base for senior inference-performance and kernel roles.
- Aggregator total-comp medians for inference-heavy employers range from about **$220K to $850K+** depending on company maturity - the spread is mostly equity.
- The top of the market is equity-dominated and reaches seven figures; that is not the median offer.

Negotiation levers: competing offers, level, equity refresh, start date, scope.

> [!warning] Evidence discipline
> Stages count as done when you can answer the checkpoint **out loud** and have the artifacts to prove it. Numbers in this guide are order-of-magnitude sanity checks, not vendor guarantees.

---

## S0 - Warm-up: systems and math

**Goal:** the vocabulary the rest of the path assumes - the memory hierarchy, concurrency, and the math notation.

**Duration:** 2-3 weeks.

**Resources**

- **Computer Systems: A Programmer's Perspective (CS:APP)** - Bryant & O'Hallaron - [csapp.cs.cmu.edu](https://csapp.cs.cmu.edu) - `Intermediate`. Memory hierarchy, caching, concurrency, linking. Read the memory-hierarchy and concurrency chapters at minimum.
- **Mathematics for Machine Learning** - Deisenroth, Faisal & Ong - [mml-book.github.io](https://mml-book.github.io) - `Beginner`. Free PDF; use as reference.
- **CS61C** - UC Berkeley - [cs61c.org](https://cs61c.org) - computer organization, RISC-V, GPUs.
- **CMU 15-213 Introduction to Computer Systems** - CMU - [cs.cmu.edu/~213](https://www.cs.cmu.edu/~213/) - the course behind CS:APP: memory hierarchy, caching, concurrency, linking.

**Checkpoint**

- [ ] I can explain the cache hierarchy and estimate the cost of a cache miss vs an HBM access.
- [ ] I can read matrix/vector notation and probability expressions without pausing.
- [ ] I have written and debugged a concurrent program (threads + locks).

---

## S1 - Deep-learning foundations

**Goal:** build and train small networks from first principles; understand backprop, softmax and loss functions.

**Duration:** 4-6 weeks.

**Resources**

*Books*
- **Understanding Deep Learning** - Simon Prince - [udlbook.com](https://udlbook.com) - `Intermediate`. Free PDF + exercises; best first-principles DL book.
- **Dive into Deep Learning** - Zhang, Lipton, Li & Smola - [d2l.ai](https://d2l.ai) - `Beginner`. Runnable notebooks.
- **Neural Networks and Deep Learning** - Michael Nielsen - [neuralnetworksanddeeplearning.com](http://neuralnetworksanddeeplearning.com) - `Beginner`. Gentle backprop intro.
- **Deep Learning** - Goodfellow, Bengio & Courville - [deeplearningbook.org](https://www.deeplearningbook.org) - `Advanced`. Reference.
- **Deep Learning: Foundations and Concepts** - Bishop & Bishop - [bishopbook.com](https://www.bishopbook.com) - `Advanced`. Optional depth.
- **Probabilistic Machine Learning** - Kevin Murphy - [probml.github.io/pml-book](https://probml.github.io/pml-book) - `Advanced`. For probabilistic grounding.

*Videos*
- **Neural Networks: Zero to Hero** - Karpathy - [playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) - `Beginner-Intermediate`. micrograd -> makemore. Code: [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero).
- **Intro to Large Language Models** - Karpathy - [YouTube](https://www.youtube.com/watch?v=zjkBMFhNj_g) - `Beginner`. One-hour conceptual overview.

*Courses*
- **CS229 Machine Learning** - Stanford - [cs229.stanford.edu](https://cs229.stanford.edu) - math foundations.
- **CS224N NLP with Deep Learning** - Stanford - [cs224n.stanford.edu](https://cs224n.stanford.edu) - transformers + NLP.
- **Machine Learning** - Oxford - [cs.ox.ac.uk ML 2026-27](https://www.cs.ox.ac.uk/teaching/courses/2026-2027/ml/) - academic alternative.
- **CMU 11-785 Introduction to Deep Learning** - CMU - [deeplearning.cs.cmu.edu](https://deeplearning.cs.cmu.edu/) - full lecture videos; one of the best academic DL course sequences.

**Projects**

- **micrograd** - Karpathy - [GitHub](https://github.com/karpathy/micrograd). Build a tiny autograd engine alongside Zero to Hero.

**Checkpoint**

- [ ] I can derive and implement backprop for a 2-layer MLP from scratch.
- [ ] I can explain softmax, cross-entropy and why log-sum-exp is needed for stability.
- [ ] I have trained something small end to end and can read its loss curves.

---

## S2 - LLM internals

**Goal:** understand the transformer block down to the attention math, and the design choices that matter at inference time.

**Duration:** 3-4 weeks.

**Resources**

*Books and explainers*
- **Build a Large Language Model (From Scratch)** - Sebastian Raschka - [book page](https://www.manning.com/books/build-a-large-language-model-from-scratch) - `Intermediate`. Code-first GPT build; the best bridge from DL theory to LLM internals.
- **The Illustrated Transformer** - Jay Alammar - [jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer/) - `Beginner`. 30 minutes, high return.
- **The Annotated Transformer** - Harvard NLP - [nlp.seas.harvard.edu/annotated-transformer](https://nlp.seas.harvard.edu/annotated-transformer/) - `Intermediate`. Line-by-line PyTorch implementation.

*Videos*
- **Deep Dive into LLMs like ChatGPT** - Karpathy - [YouTube](https://www.youtube.com/watch?v=7xTGNNLPyMI) - `Intermediate`. The best single video on how a ChatGPT-class model is built and run.
- **How I use LLMs** - Karpathy - [YouTube](https://www.youtube.com/watch?v=EWvNQjAaOHw) - `Beginner`.
- **Stanford CS336 lectures** - [playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) - `Advanced`.

*Courses*
- **CS336 Language Modeling from Scratch** - Stanford - [cs336.stanford.edu](https://cs336.stanford.edu) - `Advanced`. Highest-signal LLM course; do the assignments.
- **CMU 11-711 Advanced NLP / 11-667 Large Language Models** - CMU - [CMU course catalog](https://coursecatalog.web.cmu.edu/) - graduate LLM courses covering attention, training and inference (current listings in the catalog).
- **Ahead of AI** - Sebastian Raschka - [magazine.sebastianraschka.com](https://magazine.sebastianraschka.com) - architecture comparisons and inference explainers.

*Papers*

- **⭐ [Attention Is All You Need](https://arxiv.org/abs/1706.03762)** - 2017 - arXiv:1706.03762. The transformer; attention is the only quadratic-in-sequence operator in the block.
- **⭐ [Rotary position embeddings (RoPE)](https://arxiv.org/abs/2104.09864)** - 2021 - arXiv:2104.09864. Why RoPE extrapolates poorly and how context extension modifies it.
- **⭐ [Grouped-query attention (GQA)](https://arxiv.org/abs/2305.13245)** - 2023 - arXiv:2305.13245. The canonical KV-cache/bandwidth reduction paper.
- **⭐ [Multi-head latent attention (MLA) report](https://arxiv.org/abs/2405.04434)** - 2024 - arXiv:2405.04434. Low-rank KV compression + decoupled RoPE; expect MLA vs GQA questions (cache size, arithmetic, absorbed weights).
- [Tensor Product Attention](https://arxiv.org/abs/2501.06425) - 2025 - arXiv:2501.06425. Tensor-decomposed Q/K/V to shrink KV cache, RoPE-compatible.

**Projects**

- **nanoGPT** - [GitHub](https://github.com/karpathy/nanoGPT). Read it, then modify: add a KV cache, change attention, profile it.
- **build-nanogpt** - [GitHub](https://github.com/karpathy/build-nanogpt). Companion code for "Let's reproduce GPT-2".

**Checkpoint**

- [ ] I can whiteboard a transformer block with shapes for every tensor.
- [ ] I can explain MHA vs MQA vs GQA vs MLA and compute KV bytes/token for each.
- [ ] I can explain RoPE mathematically and why context extension is hard.
- [ ] Drill: [[#A. Inference physics and roofline (18)]] questions 1-2.

---

## S3 - GPU and kernel engineering

**Goal:** think in warps, bytes and cycles; write and optimize real kernels.

**Duration:** 6-8 weeks.

**Resources**

*Books and references*
- **Programming Massively Parallel Processors (PMPP)** - Hwu, Kirk & El Hajj - [Elsevier companion site](https://shop.elsevier.com/books/book-companion/9780323912310) - `Intermediate`. The canonical CUDA textbook; 4th ed. (2022), 5th ed. appeared in 2026. Pair with the [GPU Glossary](https://github.com/modal-labs/gpu-glossary).

*Courses*
- **CS149 Parallel Computing** - Stanford - [cs149.stanford.edu](https://cs149.stanford.edu) - parallel patterns, CUDA, performance analysis.
- **CS217 Hardware Accelerators for ML** - Stanford - [cs217.stanford.edu](https://cs217.stanford.edu) - chip-level view: dataflows, systolic arrays.
- **MIT 6.172 Performance Engineering** - MIT - [MIT OCW](https://ocw.mit.edu/courses/6-172-performance-engineering-of-software-systems-fall-2018/) - caches, vectorization, bit tricks, parallelism in C. The best course for making code actually fast.
- **MIT 6.5940 EfficientML** - MIT HAN Lab - [efficientml.ai](https://efficientml.ai) - quantization, pruning, distillation, hardware-aware design.
- **CMU 15-418/618 Parallel Computer Architecture** - CMU - [cs.cmu.edu/~418](https://www.cs.cmu.edu/~418/) - deeper on hardware than CS149.

*Videos*
- **GPU MODE lectures** - [YouTube](https://www.youtube.com/@GPUMODE) - `Advanced`. The kernel-engineering lecture series; slides/code: [gpu-mode/lectures](https://github.com/gpu-mode/lectures).
- **Stanford CS149 lectures** - [playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMp7MTFr4hQsDEcX7Bx6Odp) - `Intermediate`.
- **MIT HAN Lab videos** - [YouTube](https://www.youtube.com/c/MITHANLab) - `Advanced`. EfficientML lectures.

*Blogs*
- **Horace He's blog** - [horace.io](https://horace.io) - [Making DL Go Brrrr](https://horace.io/brrr_intro.html): compute vs memory bound intuition.
- **Tri Dao** - [tridao.me](https://tridao.me) - FlashAttention-4, SonicMoE (2026) kernel writeups.
- **GPU vendor technical blog** - [developer.nvidia.com/blog](https://developer.nvidia.com/blog) - CUDA, TensorRT-LLM, Triton from the source.
- **How to Optimize a CUDA Matmul Kernel** - Simon Boehm - [siboehm.com/articles/22/CUDA-MMM](https://siboehm.com/articles/22/CUDA-MMM) - the best kernel tutorial on the internet.
- **Matmul engineering series** - Aleksa Gordic - [aleksagordic.com/blog/matmul](https://www.aleksagordic.com/blog/matmul) - long-form; read after Boehm.

*Papers*

- **⭐ [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785)** - 2009 - CACM. min(peak FLOPs, bandwidth × arithmetic intensity); the ridge point. The single most useful mental model.
- **⭐ [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)** - 2022 - arXiv:2205.14135. Tiling in SRAM, no N×N matrix in HBM.
- **⭐ [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)** - 2023 - arXiv:2307.08691.
- **⭐ [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)** - 2024 - arXiv:2407.08608. Hopper: async WGMMA/TMA, warp specialization, FP8 with error correction.
- [FlashInfer](https://arxiv.org/abs/2501.01005) - 2025 - arXiv:2501.01005. Kernel library for serving primitives.
- **⭐ [Hopper architecture microbenchmarking analysis](https://dl.acm.org/doi/10.1145/3856813)** - 2025 - ACM TOCS. SM structure, tensor cores, TMA, memory hierarchy, achievable numbers.
- [Hopper GPU microbenchmarking (IPDPS version)](https://www.computer.org/csdl/proceedings-article/ipdps/2024/871100a656/1YpzYLNOjHG) - 2024 - IPDPS 2024.
- **⭐ [Blackwell architecture microbenchmarking analysis](https://arxiv.org/abs/2512.02189)** - 2025 - arXiv:2512.02189 (IPDPS 2026). HBM3e, tensor cores, low-precision capabilities.
- [RTX Blackwell microbenchmarking](https://www.computer.org/csdl/proceedings-article/hipcw/2025/453800a309/2fmcnaSb8T6) - 2025 - HIPC 2025 workshop.
- [Dissecting GPU Utilization for LLM Inference on Hopper](https://arxiv.org/abs/2609.12923) - 2026 - arXiv:2609.12923.
- [Microbenchmark-Driven Analytical Performance Modeling Across GPUs](https://arxiv.org/abs/2605.04178) - 2026 - arXiv:2605.04178.
- **⭐ [InferenceMAX: open benchmark suite across chips and stacks](https://vllm.ai/blog/2025-10-09-blackwell-inferencemax)** - 2025 - vLLM blog. See also [InferenceX v2 comparison](https://inferencex.semianalysis.com/blog/inferencex-v2-nvidia-blackwell-vs-amd-vs-hopper).

**Projects**

- **GPU Puzzles** - Sasha Rush - [GitHub](https://github.com/srush/GPU-Puzzles). Fastest way to internalize warps, blocks, shared memory.
- **Triton tutorials** - [tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html). Vector add -> matmul -> softmax -> attention.
- **Triton Puzzles** - Sasha Rush - [GitHub](https://github.com/srush/Triton-Puzzles).
- **LLM Training Puzzles** - Sasha Rush - [GitHub](https://github.com/srush/LLM-Training-Puzzles).
- **LeetGPU** - [leetgpu.com](https://leetgpu.com). Interview-style GPU problems.
- **KernelBench** - [GitHub](https://github.com/ScalingIntelligence/KernelBench). Kernel-generation benchmark.
- **llm.c** - [GitHub](https://github.com/karpathy/llm.c). Raw C/CUDA.
- **FlashAttention** - [GitHub](https://github.com/Dao-AILab/flash-attention). Read kernels once you can write Triton attention.
- **CUTLASS** - [GitHub](https://github.com/NVIDIA/cutlass). Production GEMM templates; don't start here.

**Checkpoint**

- [ ] I can explain coalescing, bank conflicts and warp divergence and fix each in code.
- [ ] I have written a tiled GEMM and measured it against cuBLAS-style baselines.
- [ ] I have profiled a kernel with Nsight Compute and reported a before/after improvement.
- [ ] Drill: [[#I. Attention and FlashAttention (14)]], [[#J. GPU architecture and memory hierarchy (16)]], [[#K. CUDA and Triton kernels (22)]].

---

## S4 - ML systems and scaling

**Goal:** reason about a whole system - data, model, hardware - and do the scaling arithmetic that inference planning depends on.

**Duration:** 4-6 weeks.

**Resources**

*Books*
- **Machine Learning Systems: Principles and Practices** - Vijay Janapa Reddi - [mlsysbook.ai](https://mlsysbook.ai) - `Intermediate`. Harvard's open textbook (MIT Press 2026); D-A-M taxonomy, the iron law, serving/optimization. Course: Harvard CS249r.
- **How to Scale Your Model** - Austin, Douglas, Frostig et al. - [jax-ml.github.io/scaling-book](https://jax-ml.github.io/scaling-book) - `Advanced`. The single best free explanation of inference arithmetic: rooflines, sharded matmuls, FLOPs/KV math. Read [inference](https://jax-ml.github.io/scaling-book/inference), [applied inference](https://jax-ml.github.io/scaling-book/applied-inference), [GPUs](https://jax-ml.github.io/scaling-book/gpus) even if you never touch a TPU.
- **Designing Machine Learning Systems** - Chip Huyen - [huyenchip.com/books](https://huyenchip.com/books) - `Intermediate`. The standard ML-systems-design reference.
- **AI Engineering** - Chip Huyen - [huyenchip.com/books](https://huyenchip.com/books) - `Intermediate`. The LLM application stack, inference optimization and serving trade-offs.
- **Machine Learning Compilation** - Tianqi Chen et al. - [mlc.ai](https://mlc.ai) - `Advanced`. What happens between PyTorch and the GPU.

*Courses*
- **CMU 10-414/714 Deep Learning Systems** - CMU - [dlsyscourse.org](https://dlsyscourse.org) - build an autograd engine, a compiler and a GPU backend.
- **CMU 15-442/642 ML Systems** - CMU - [mlsyscourse.org](https://mlsyscourse.org) - Spring 2026 edition.
- **Harvard CS249r** - Harvard - [mlsysbook.ai](https://mlsysbook.ai) - course behind the ML Systems textbook.
- **MLS open course** - Edinburgh - [opencourse.inf.ed.ac.uk/mls](https://opencourse.inf.ed.ac.uk/mls) - full semester materials.
- **CMSC828G ML systems** - Maryland - [course page](https://hyfshishen.github.io/teaching/teaching-26fall-cmsc828g) - Fall 2026 graduate syllabus.
- **AI4103 ML Systems** - Plaksha - [ai4103-mlsys.github.io](https://ai4103-mlsys.github.io) - free video lectures, slides.

*Papers*

- **⭐ [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)** - 2020 - arXiv:2001.08361. Loss follows power laws in parameters, data and compute.
- **⭐ [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)** - 2022 - arXiv:2203.15556. Models and tokens scale together (~20 tokens/parameter); directly relevant to cost trade-offs.
- [Reconciling the two scaling-law studies](https://arxiv.org/abs/2406.12907) - 2024 - arXiv:2406.12907. Why they disagree (FLOP accounting, fitting choices).
- [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.10439) - 2022 - arXiv:2211.10439. Inference-specific scaling math: memory, latency and parallelism trade-offs.

**Projects**

- **tinygrad** - [GitHub](https://github.com/tinygrad/tinygrad). Read the tensor/op layers after S3 to see how frameworks really work.

**Checkpoint**

- [ ] I can explain the iron law of ML systems and place inference optimizations on it.
- [ ] I can compute KV bytes, weights, FLOPs and a roofline bound for a given model and GPU.
- [ ] I can explain what scaling laws do and do not say about inference cost.

---

## S5 - Distributed systems

**Goal:** the systems vocabulary for serving at scale - consistency, replication, queues, failure.

**Duration:** 4-6 weeks (skim for Track B).

**Resources**

*Books*
- **Designing Data-Intensive Applications (DDIA)** - Martin Kleppmann - [dataintensive.net](https://dataintensive.net) - `Intermediate`. Replication, partitioning, consistency, consensus: the bible for serving clusters and control planes.
- **Distributed Systems** - van Steen & Tanenbaum - [distributed-systems.net](https://www.distributed-systems.net) - `Intermediate`. Free academic alternative.

*Course*
- **MIT 6.5840/6.824 Distributed Systems** - MIT - [pdos.csail.mit.edu/6.824](https://pdos.csail.mit.edu/6.824) - labs (Raft, KV store, sharded KV) map directly onto serving control planes.
- **CMU 15-440/640 Distributed Systems** - CMU - [cs.cmu.edu/~440](https://www.cs.cmu.edu/~440/) - the CMU counterpart; pair with 15-712 Advanced Operating and Distributed Systems for storage/consensus depth.

**Checkpoint**

- [ ] I can explain replication, consistency and consensus, and where a serving control plane needs each.
- [ ] I have implemented or read a Raft implementation.
- [ ] I can reason about backpressure and queues in a request-serving system.

---

## S6 - Serving engines and systems

**Goal:** understand the engine as an operating system: scheduler, KV manager, executor, frontend - and the systems papers that define today's defaults.

**Duration:** 6-8 weeks.

**Resources**

*Books*
- **Inference Engineering** - Philip Kiely - [baseten.co/inference-engineering](https://www.baseten.co/inference-engineering) - `Intermediate`. Free online book on serving LLMs in production: hardware, batching, latency/throughput. Start here for the inference-specific framing.
- **Inference Engineering** - Iozzia & Martra - [free eBook](https://www.manning.com/books/inference-engineering) - `Intermediate`. Broader practitioner treatment.
- **LLM Inference Handbook** - [handbook.modular.com](https://handbook.modular.com/) - `Intermediate`. Free online handbook from an inference-runtime team: prefill/decode, P/D disaggregation, GPU architecture fundamentals, kernel optimization, metrics.
- **AI Systems Performance Engineering companion repo** - Chris Fregly - [github.com/cfregly/ai-performance-engineering](https://github.com/cfregly/ai-performance-engineering) - `Advanced`. Labs for GPU optimization, distributed training, inference scaling.

*Courses*
- **CMU 11-968 LLM Systems** - CMU - [syllabus PDF](https://www.cmu.edu/online/welcome/pdfs/11968-llm-systems-syllabus-f25.pdf) - serving, scheduling, memory, distributed inference.
- **Stanford CS349D AI Inference Infrastructure** - [web.stanford.edu/class/cs349d](https://web.stanford.edu/class/cs349d).

*Blogs and talks*
- **Lil'Log** - Lilian Weng - [lilianweng.github.io](https://lilianweng.github.io) - start with [Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/): still one of the best single overviews of KV cache, batching and quantization.
- **vLLM project blog** - [vllm.ai/blog](https://vllm.ai/blog) - [Anatomy of vLLM](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm), V1, KV offload, 2026 hardware posts.
- **SGLang project blog** - [lmsys.org/blog](https://lmsys.org/blog) - RadixAttention, structured generation, serving comparisons.
- **Data platform engineering blog** - [databricks.com/blog](https://www.databricks.com/blog) - [LLM Inference Performance Engineering: Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices).
- **Cloud serving platform blog** - [anyscale.com/blog](https://www.anyscale.com/blog) - Ray serving, continuous batching.
- **Serverless GPU platform blog** - [modal.com/blog](https://modal.com/blog) - serverless GPU economics; 2026 spec-decoding and trillion-token posts.
- **Inference platform engineering blog** - [baseten.co/blog](https://www.baseten.co/blog/) - production inference writeups.
- **MLSys 2025 proceedings & talks** - [mlsys.org/Conferences/2025](https://mlsys.org/Conferences/2025).
- **OSDI 2025/2026 proceedings** - [OSDI '25](https://www.usenix.org/conference/osdi25) · [OSDI '26](https://www.usenix.org/conference/osdi26). Start with Orca.

*Papers*

- **⭐ [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)** - 2022 - OSDI '22. Iteration-level scheduling (continuous batching) + selective batching: the ancestor of every modern engine.
- **⭐ [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)** - 2023 - arXiv:2309.06180 (SOSP 2023). vLLM; 2-4× throughput at equal latency.
- [vAttention: Dynamic Memory Management without PagedAttention](https://arxiv.org/abs/2405.04437) - 2024 - arXiv:2405.04437. CUDA virtual-memory counterpoint.
- **⭐ [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)** - 2024 - arXiv:2312.07104 (NeurIPS 2024). RadixAttention prefix reuse + structured-generation frontend.
- **⭐ [Taming Throughput-Latency Tradeoff with Sarathi-Serve](https://arxiv.org/abs/2403.02310)** - 2024 - arXiv:2403.02310. Chunked prefill + stall-free scheduling; 2.6× capacity for a 7B on one A100, 5.6× with PP for a 180B vs vLLM.
- [SARATHI: Piggybacking Decodes with Chunked Prefills](https://arxiv.org/abs/2308.16369) - 2023 - arXiv:2308.16369. The original analysis.
- **⭐ [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Serving](https://arxiv.org/abs/2401.09670)** - 2024 - arXiv:2401.09670. P/D on separate resources, goodput under SLOs.
- [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://arxiv.org/abs/2311.18677) - 2023 - arXiv:2311.18677 (ISCA 2024).
- **⭐ [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079)** - 2024 - arXiv:2407.00079. KV pool across GPU/DRAM/SSD, KVCache-centric scheduler, early rejection; 525% throughput gain in simulation, 75% more requests in production.
- [Llumnix: Dynamic Scheduling for LLM Serving](https://arxiv.org/abs/2309.15123) - 2023 - arXiv:2309.15123. Live migration.
- [DeepSpeed Inference: Efficient Inference of Transformer Models at Unprecedented Scale](https://arxiv.org/abs/2207.00032) - 2022 - arXiv:2207.00032.
- [DeepSpeed-FastGen](https://arxiv.org/abs/2401.08671) - 2024 - arXiv:2401.08671. Dynamic SplitFuse.
- [Vidur](https://github.com/microsoft/vidur) - Discrete-event inference simulator for configuration search (batch, TP/PP, replicas, scheduler).
- [llm-d](https://github.com/llm-d/llm-d) - 2025- - Kubernetes-native distributed inference stack around vLLM/SGLang.
- **⭐ [From Inference Engine to Inference Control Plane](https://arxiv.org/abs/2609.23130)** - 2026 - arXiv:2609.23130. "Engine vs platform" framing.
- [Dynamo](https://github.com/ai-dynamo/dynamo) - 2025- - distributed inference framework: disaggregated serving, KV-aware routing, Planner; TensorRT-LLM/SGLang/vLLM backends.
- [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) - 2023- - in-flight batching, paged KV, FP8/FP4.

**Projects**

- **mini-sglang** - [GitHub](https://github.com/sgl-project/mini-sglang). The "write your own serving engine" project: scheduler, memory manager, frontend, kernels.
- **MLPerf Inference** - [github.com/mlcommons/inference](https://github.com/mlcommons/inference). Reference implementations for the industry-standard inference benchmark.
- **vLLM good-first issues** - [issue list](https://github.com/vllm-project/vllm/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22). Fixing one is the strongest portfolio signal for inference roles.
- **SGLang good-first issues** - [issue list](https://github.com/sgl-project/sglang/issues?q=is%3Aopen+label%3A%22good+first+issue%22).
- **FlashInfer** - [GitHub](https://github.com/flashinfer-ai/flashinfer). Kernel library for serving primitives.
- **TensorRT-LLM** - [GitHub](https://github.com/NVIDIA/TensorRT-LLM) · **Triton** - [GitHub](https://github.com/triton-lang/triton) · **mistral.rs** - [GitHub](https://github.com/ericlbuehler/mistral.rs) · **candle** - [GitHub](https://github.com/huggingface/candle).

**Checkpoint**

- [ ] I can trace one request through frontend, scheduler, KV manager, executor and sampler.
- [ ] I can define TTFT, TPOT/ITL, end-to-end latency and goodput, and say which one an SLO uses.
- [ ] I can list the four parts of a reproducible benchmark and one mistake each part prevents.
- [ ] I have built a benchmark harness and written a tuning report.
- [ ] Drill: [[#A. Inference physics and roofline (18)]], [[#B. KV cache and memory math (18)]], [[#C. Serving engines and PagedAttention (18)]], [[#D. Scheduling, SLOs and admission (14)]], [[#E. Metrics and benchmarking (12)]], [[#F. Prefill, decode and disaggregation (14)]].

---

## S7 - The optimization stack

**Goal:** the four levers that define inference performance - precision, speculation, sharding, sparsity - plus reasoning workloads and RL inference.

**Duration:** 6-8 weeks.

### 7.1 Quantization and numerics

**Resources**
- **Tim Dettmers** - [timdettmers.com](https://timdettmers.com) - the quantization author's GPU guides and explainers.
- **MIT 6.5940 EfficientML** - [efficientml.ai](https://efficientml.ai) - lectures on quantization and pruning (also listed in S3).

**Papers**

- **⭐ [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)** - 2022 - arXiv:2208.07339. Outlier features as the central problem.
- **⭐ [GPTQ: Accurate Post-Training Quantization](https://arxiv.org/abs/2210.17323)** - 2022 - arXiv:2210.17323. Second-order one-shot weight quantization.
- **⭐ [AWQ: Activation-aware Weight Quantization](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html)** - 2024 - MLSys 2024 (arXiv:2306.00978). Salient-channel protection.
- **⭐ [SmoothQuant](https://proceedings.mlr.press/v202/xiao23c.html)** - 2023 - ICML 2023 (arXiv:2211.10438). Outlier migration for W8A8.
- **⭐ [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)** - 2022 - arXiv:2209.05433. E4M3 vs E5M2, scaling.
- **⭐ [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf)** - 2024 - NeurIPS 2024. Hadamard rotations.
- **⭐ [SpinQuant: LLM Quantization with Learned Rotations](https://proceedings.iclr.cc/paper_files/paper/2025/file/e5b1c0d4866f72393c522c8a00eed4eb-Paper-Conference.pdf)** - 2025 - ICLR 2025.
- ["Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs](https://aclanthology.org/2025.acl-long.1304.pdf) - 2025 - ACL 2025. What holds up in production.
- [A Comprehensive Evaluation on Quantization Techniques](https://arxiv.org/abs/2507.17417) - 2025 - arXiv:2507.17417.
- [Sensitivity-aware layer-wise mixed-precision KV quantization](https://proceedings.mlr.press/v267/li25dd.html) - 2025 - ICML 2025.
- [Adaptive key-value quantization](https://proceedings.mlr.press/v267/shutova25a.html) - 2025 - ICML 2025.
- [KV Cache Transform Coding for Compact Storage](https://proceedings.iclr.cc/paper_files/paper/2026/file/3fb6f10bd2784f6cfb6a6ed6280df40c-Paper-Conference.pdf) - 2026 - ICLR 2026.
- [Optimizing LLM Training Using FP4 Quantization](https://proceedings.mlr.press/v267/wang25ae.html) - 2025 - ICML 2025. Background for why FP4 inference is viable.
- [Block Rotation is All You Need for MXFP4 Quantization](https://proceedings.mlr.press/v306/shao26g.html) - 2026 - PMLR 2026. The 2026 FP4 wave on Blackwell-class hardware.
- [Benchmarking PTQ under Microscaling Floating Point Formats](https://aclanthology.org/2026.acl-long.1854.pdf) - 2026 - ACL 2026.

**Project:** **torchao** - [github.com/pytorch/ao](https://github.com/pytorch/ao) - apply the quantization papers.

**Checkpoint:** drill [[#L. Quantization and numerics (18)]].

### 7.2 Speculative decoding and constrained decoding

**Papers**

- **⭐ [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a)** - 2023 - ICML 2023. Draft-model speculation with rejection sampling that provably preserves the target distribution.
- **⭐ [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)** - 2023 - arXiv:2302.01318.
- [Medusa: Multiple Decoding Heads](https://proceedings.mlr.press/v235/cai24b)** - 2024 - ICML 2024 (arXiv:2401.10774). Tree verification with tree attention.
- **⭐ [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://proceedings.mlr.press/v235/li24bt.html)** - 2024 - ICML 2024 (arXiv:2401.15077). Feature-level drafting.
- [EAGLE-2: Dynamic Draft Trees](https://aclanthology.org/2024.emnlp-main.422.pdf) - 2024 - EMNLP 2024.
- **⭐ [EAGLE-3: Scaling up Inference Acceleration via Training-Time Test](https://arxiv.org/abs/2503.01840)** - 2025 - arXiv:2503.01840.
- [Break the Sequential Dependency: Lookahead Decoding](https://proceedings.mlr.press/v235/fu24a.html) - 2024 - ICML 2024.
- [A Survey of Speculative Decoding](https://arxiv.org/abs/2401.07851) - 2024 - arXiv:2401.07851.
- [Grammar-constrained generation with layer-contrastive intervention](https://arxiv.org/abs/2612.20920) - 2026 - arXiv:2612.20920 (AAAI 2027).

**Project:** a speculative-decoding lab: integrate a draft model into a serving engine, measure acceptance rate by domain, and report the end-to-end win or loss.

**Checkpoint:** drill [[#M. Speculative decoding (14)]].

### 7.3 Parallelism and distributed inference

**Papers**

- [Megatron-LM: Model Parallelism](https://arxiv.org/abs/1909.08053) - 2019 - arXiv:1909.08053. Tensor parallelism; the basis of most inference TP layouts.
- [ZeRO](https://arxiv.org/abs/1910.02054) - 2019 - arXiv:1910.02054. FSDP ancestor.
- **⭐ [MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism](https://arxiv.org/abs/2504.02263)** - 2025 - arXiv:2504.02263 (SIGCOMM 2025). Splits attention and expert/FFN pools; the key 2025 EP-for-serving paper.
- [Communication-efficient MoE inference via KV-head-aligned expert clusters](https://arxiv.org/abs/2605.06206) - 2026 - arXiv:2605.06206.

**Checkpoint:** drill [[#G. Parallelism and distributed inference (18)]].

### 7.4 Mixture of experts

**Papers**

- **⭐ [Switch Transformers](https://arxiv.org/abs/2101.03961)** - 2022 - arXiv:2101.03961. Top-1 routing, capacity factor, load balancing.
- **⭐ [Open sparse MoE report (8 experts, top-2)](https://arxiv.org/abs/2401.04088)** - 2024 - arXiv:2401.04088. 47B total / 13B active; the standard MoE economics example.
- **⭐ [Frontier open MoE technical report (671B total / 37B active, MLA, FP8)](https://arxiv.org/abs/2412.19437)** - 2024 - arXiv:2412.19437. Shared experts, aux-loss-free balancing, multi-token prediction. The most important open MoE-inference reference.
- **⭐ [MegaBlocks: Efficient Sparse Training with Mixture-of-Experts](https://proceedings.mlsys.org/paper_files/paper/2023/hash/5a54f79333768effe7e8927bcccffe40-Abstract-mlsys2023.html)** - 2023 - MLSys 2023 (arXiv:2211.15841). Dropless dispatch; why capacity factors hurt.
- **⭐ [DeepEP: An Efficient Expert-Parallel Communication Library](https://github.com/deepseek-ai/DeepEP)** - EP all-to-all dispatch/combine over NVLink and RDMA with low-latency kernels.

**Checkpoint:** drill [[#H. Mixture of experts (12)]].

### 7.5 Reasoning models and test-time compute

**Papers**

- **⭐ [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314)** - 2024 - arXiv:2408.03314. Compute-optimal allocation between verifier search and adaptive sampling.
- **⭐ [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393)** - 2025 - arXiv:2501.19393. 1K curated samples + budget forcing.
- **⭐ [Reasoning via RL report](https://arxiv.org/abs/2501.12948)** - 2025 - arXiv:2501.12948 (published in Nature 2025). Pure-RL training eliciting long chain-of-thought; for inference engineers, extremely long KV-heavy decodes and reasoning-aware scheduling.
- [Open dense+MoE technical report (thinking budgets)](https://arxiv.org/abs/2505.09388) - 2025 - arXiv:2505.09388.

**Checkpoint:** drill [[#N. Reasoning models and test-time compute at serving time (12)]].

### 7.6 RL inference

**Papers**

- **⭐ [HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)** - 2024 - arXiv:2409.19256. The design behind verl; hybrid engine shares GPUs between training and generation.
- **⭐ [OpenRLHF: Scalable and High-performance RLHF](https://arxiv.org/abs/2405.11143)** - 2024 - arXiv:2405.11143. Repo: [OpenRLHF](https://github.com/OpenLLMAI/OpenRLHF).
- **⭐ [PRIME: Process Reinforcement through Implicit Rewards](https://arxiv.org/abs/2502.01456)** - 2025 - arXiv:2502.01456.
- [INTELLECT-1 Technical Report](https://arxiv.org/abs/2412.01152) - 2024 - arXiv:2412.01152.
- [INTELLECT-2: A Reasoning Model Trained Through Globally Decentralized RL](https://arxiv.org/abs/2505.07291) - 2025 - arXiv:2505.07291. Async RL, stragglers, inference/training split.
- [INTELLECT-3 technical report](https://arxiv.org/html/2512.16144v1) - 2025 - arXiv:2512.16144.
- [verl](https://github.com/verl-project/verl) - the de facto open RL post-training framework; read the rollout-engine integration docs.

**Checkpoint:** drill [[#O. RL inference (10)]].

---

## S8 - Frontier architectures and the research radar

**Goal:** keep up with the moving frontier - sparse/linear/hybrid attention, long context, new hardware - without chasing noise.

**Duration:** ongoing; a few hours per week.

**Resources**

- **Industry and hardware analysis** - [semianalysis.com](https://semianalysis.com) - why accelerators, clusters and inference economics look the way they do.
- **PyTorch project blog** - [pytorch.org/blog](https://pytorch.org/blog) - kernel/compile/distributed updates.
- **Model-hub blog** - [huggingface.co/blog](https://huggingface.co/blog) - models, kernels, quantization.
- **Interconnects** - Nathan Lambert - [interconnects.ai](https://www.interconnects.ai) - open-model ecosystem analysis.
- **Latent Space** - swyx & Alessio Fanelli - [latent.space](https://www.latent.space) - industry interviews with infra founders.
- **Import AI** - Jack Clark - [importai.substack.com](https://importai.substack.com) - weekly broad roundup.
- **Weekly AI news roundup** - [deeplearning.ai/the-batch](https://www.deeplearning.ai/the-batch/) - news context.

**Papers**

*Sparse and linear attention*
- **⭐ [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089)** - 2025 - arXiv:2502.11089. Hierarchical compression + block selection + sliding window, trained end-to-end.
- **⭐ [Sparse attention at the frontier: lightning indexer + top-k (DSA)](https://arxiv.org/abs/2512.02556)** - 2025 - arXiv:2512.02556. Near-linear long-context cost in a frontier open model.
- [Hybrid linear-attention architecture report (delta attention)](https://arxiv.org/abs/2510.26692) - 2025 - arXiv:2510.26692.
- **⭐ [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)** - 2024 - arXiv:2412.06464 (ICLR 2025). Prerequisite for hybrid linear attention.
- **⭐ [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)** - 2023 - arXiv:2312.00752. Linear-time prefill and constant-memory decode; the classic comparison against attention.
- [Transformers are SSMs (Mamba-2)](https://arxiv.org/abs/2405.21060) - 2024 - arXiv:2405.21060. The SSD framework.
- [Efficient Attention Mechanisms for Large Language Models: A Survey](https://arxiv.org/abs/2507.19595) - 2025 - arXiv:2507.19595. A map of the design space before an interview.
- [Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](https://arxiv.org/abs/2605.22791) - 2026 - arXiv:2605.22791.
- [Sparse+linear hybrid for ultra-long context](https://arxiv.org/abs/2602.11761) - 2026 - arXiv:2602.11761.
- [Cross-layer indexing for sparse attention](https://arxiv.org/abs/2608.01662) - 2026 - arXiv:2608.01662.
- [PickPack: Scaling Context Extension to Millions of Tokens with Sparse Attention](https://arxiv.org/abs/2612.01902) - 2026 - arXiv:2612.01902.
- [Log-Linear Attention](https://proceedings.iclr.cc/paper_files/paper/2026/file/939a9a2604f13729a4ec36ad25d10c60-Paper-Conference.pdf) - 2026 - ICLR 2026.

*Long context*
- [YaRN: Efficient Context Window Extension](https://proceedings.iclr.cc/paper_files/paper/2024/file/874a4d89f2d04b4bcf9a2c19545cf040-Paper-Conference.pdf) - 2024 - ICLR 2024.
- **⭐ [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)** - 2023 - arXiv:2310.01889. Canonical context parallelism.
- [LongRoPE: Extending Context Window Beyond 2 Million Tokens](https://arxiv.org/abs/2402.13753) - 2024 - arXiv:2402.13753.
- [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) - 2023 - arXiv:2309.17453.

*2026 watchlist*
- Serving/systems: [control plane](https://arxiv.org/abs/2609.23130); [compressed paged attention for reasoning](https://arxiv.org/abs/2603.08743) (~2.1× speedup at ~95% accuracy on math); [KV-head-aligned expert clusters](https://arxiv.org/abs/2605.06206).
- Attention/long context: [2602.11761](https://arxiv.org/abs/2602.11761); [2605.22791](https://arxiv.org/abs/2605.22791); [2608.01662](https://arxiv.org/abs/2608.01662); [2612.01902](https://arxiv.org/abs/2612.01902).
- Quantization: [MXFP4 block rotation](https://proceedings.mlr.press/v306/shao26g.html); [KV transform coding](https://proceedings.iclr.cc/paper_files/paper/2026/file/3fb6f10bd2784f6cfb6a6ed6280df40c-Paper-Conference.pdf).
- Hardware: [InferenceX v2](https://inferencex.semianalysis.com/blog/inferencex-v2-nvidia-blackwell-vs-amd-vs-hopper); [GPU utilization on Hopper](https://arxiv.org/abs/2609.12923).
- Frontier reports: [2512.02556](https://arxiv.org/abs/2512.02556), [2507.20534](https://arxiv.org/abs/2507.20534), [2505.09388](https://arxiv.org/abs/2505.09388), [2501.12948](https://arxiv.org/abs/2501.12948).

**Checkpoint**

- [ ] I can place a new architecture paper on the map: what it changes (attention pattern, KV strategy, precision, routing), what it costs, and what it buys.
- [ ] I have skimmed this cycle's MLSys/OSDI proceedings for serving papers.
- [ ] I maintain a running "papers I can defend" list.

---

## S9 - Deep research and agentic search

**Goal:** the search/retrieval/agent half of the deep-research role: retrieval quality, agent harnesses, RL for search agents, evals.

**Duration:** 4-6 weeks.

**Resources**

- **Hamel Husain** - [hamel.dev](https://hamel.dev) - evals for deep-research/applied roles.
- **Eugene Yan** - [eugeneyan.com](https://eugeneyan.com) - [LLM patterns](https://eugeneyan.com/writing/llm-patterns/).
- **Open research collective blog** - [blog.eleuther.ai](https://blog.eleuther.ai) - open research depth.
- **CMU 11-642 Search Engines** - CMU - [CMU course catalog](https://coursecatalog.web.cmu.edu/) - the classic IR course behind much of the retrieval vocabulary in [[#P. Retrieval, RAG, deep research and agents (24)]].

**Papers**

- **⭐ [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)** - 2022 - arXiv:2210.03629. The template for every research agent.
- **⭐ [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)** - 2023 - arXiv:2310.11511. Adaptive retrieval + reflection tokens.
- **⭐ [Search-R1: Training LLMs to Reason and Leverage Search Engines with RL](https://arxiv.org/abs/2503.09516)** - 2025 - arXiv:2503.09516. The reference open recipe for search-agent RL.
- **⭐ [BrowseComp: A Simple Yet Challenging Benchmark for Browsing Agents](https://arxiv.org/abs/2504.12516)** - 2025 - arXiv:2504.12516.
- **⭐ [Deep-research agent system card](https://openai.com/index/introducing-deep-research/)** - 2025 - describes an o3-derived agent trained end-to-end with RL on browsing and reasoning; 26.6% on Humanity's Last Exam and 67.36 pass@1 on GAIA at launch. Know the reason -> browse -> reflect -> synthesize architecture, limits and safety posture.
- **⭐ [Open agentic MoE report (1T / 32B active)](https://arxiv.org/abs/2507.20534)** - 2025 - arXiv:2507.20534. MuonClip training, large-scale agentic data synthesis, joint RL.
- [Towards Agentic RAG with Deep Reasoning: A Survey](https://aclanthology.org/2025.findings-emnlp.648.pdf) - 2025 - EMNLP Findings 2025.
- [Data-Centric Perspectives on Agentic RAG: A Survey](https://aclanthology.org/2026.findings-acl.78.pdf) - 2026 - ACL Findings 2026.
- [A Survey of Large Language Model-Based Search Agents](https://aclanthology.org/2026.acl-long.374.pdf) - 2026 - ACL 2026.
- [DeepResearcher: Scaling Deep Research via RL in Real-world Environments](https://aclanthology.org/2025.emnlp-main.22.pdf) - 2025 - EMNLP 2025.
- [Deep Research: A Survey of Autonomous Research Agents](https://arxiv.org/abs/2508.12752) - 2025 - arXiv:2508.12752.

**Projects**

- **lm-evaluation-harness** - [GitHub](https://github.com/EleutherAI/lm-evaluation-harness). Standard evaluation harness; useful for deep-research-style experiments and reproducibility.
- **nanochat** - Karpathy - [GitHub](https://github.com/karpathy/nanochat). End-to-end ChatGPT clone: tokenizer, pretraining, SFT, RL, eval, serving - the best capstone in this guide.

**Checkpoint**

- [ ] I can design a deep-research agent and its eval suite on a whiteboard.
- [ ] I can explain HNSW, hybrid retrieval and reranking trade-offs with numbers.
- [ ] Drill: [[#P. Retrieval, RAG, deep research and agents (24)]].

---

## S10 - Interview preparation

**Goal:** convert the path into offers: know the rounds, drill the bank, rehearse out loud, and run a 6-week sprint before interviews.

**Duration:** 4-6 weeks before interviews (S9 in the old numbering is folded here).

### 10.1 What each round tests

| Round | What they want to see | How to prep |
|---|---|---|
| Coding screen | Clean, testable code on a multi-part problem; often practical rather than pure algorithms | Pattern practice + multi-part builds (allocator, ledger, iterator, KV store) |
| Systems/low-level coding | Concurrency, memory, C++ or realistic repo tasks | MIT 6.172 + CS:APP chapters; write a thread-safe KV store |
| Inference deep dive | Roofline arithmetic, KV cache, batching, parallelism, profiling | [[#10.4 The arithmetic you must do cold]] |
| Kernel round | Write/optimize a kernel and explain choices aloud | S3 projects -> LeetGPU |
| ML system design | Requirements -> capacity math -> architecture -> failure modes | [[#10.3 The inference system design framework]] |
| Research/paper discussion | Depth on one paper, taste, ability to critique | Paper order below |
| Project presentation | One hard thing end to end, with numbers | 10-minute story with a metric, a bug, a trade-off |
| Values/behavioral | Mission fit, honest views, collaboration | [[#10.6 Behavioral and values]] |

> [!tip] The 7-week paper order
> 1. **Week 1 - mental models:** Roofline (2009) -> Attention Is All You Need -> GPTQ/AWQ/SmoothQuant abstracts -> FlashAttention-1.
> 2. **Week 2 - kernels and cache:** FlashAttention-2/3 -> PagedAttention/vLLM -> GQA -> MLA.
> 3. **Week 3 - serving:** Orca -> Sarathi-Serve -> DistServe -> Splitwise -> SGLang -> Mooncake.
> 4. **Week 4 - decoding and reasoning:** speculative decoding -> EAGLE-3 -> test-time compute scaling -> s1 -> reasoning-via-RL report.
> 5. **Week 5 - MoE and RL systems:** Switch -> sparse MoE report -> frontier MoE report -> MegaBlocks -> DeepEP -> MegaScale-Infer -> HybridFlow -> PRIME -> INTELLECT-2.
> 6. **Week 6 - agents and deep research:** ReAct -> Self-RAG -> Search-R1 -> BrowseComp -> deep-research system card -> agentic MoE report -> one agentic-RAG survey.
> 7. **Week 7 - current frontier:** DSA sparse-attention report -> hybrid linear attention -> 2026 watchlist -> InferenceX v2.

> [!important] The five papers not to skip for any inference interview
> FlashAttention, PagedAttention/vLLM, Sarathi-Serve (or DistServe), a frontier MoE technical report, and a reasoning-via-RL report. For deep-research roles add ReAct, Self-RAG, Search-R1 and BrowseComp.

### 10.2 The question bank

> [!info] How this was assembled
> Collected from public question collections, per-topic question banks, prep guides and candidate reports across 2026 loops, then deduplicated and generalized. Every question is employer-neutral. Source collections are listed in [[#10.8 Prep resources and question collections]].

#### A. Inference physics and roofline (18)

1. Why is batch-1 decode memory-bandwidth-bound rather than compute-bound? Walk the numbers on an H100.
2. Derive FLOPs per token from a model config. Where does the 2N rule stop being accurate?
3. At what batch size does decode become compute-bound for a 70B on an H100? On a B200?
4. Rank the decode-time arithmetic intensity of QKV projection, attention, MLP and LM head. Which can fusion help?
5. An 8B model at batch 1 should take ~4.8 ms per step on an H100 but takes 12 ms. Name the three likeliest causes with numbers.
6. Prefill turns compute-bound after a few hundred tokens. Why, and how long does a 4K prompt take on a 70B?
7. Design a roofline-based model that predicts TTFT and TPOT for any model/GPU/batch. Where will it be wrong?
8. What is the ridge point of an H100, and what does crossing it mean for a kernel?
9. Compute the theoretical minimum latency of one decode step for a 70B in FP16 on 8×H100 with TP=8.
10. Why does doubling batch roughly double throughput at small batch but barely change per-token latency?
11. What fraction of HBM bandwidth can a well-written GEMV achieve, and what stops you from 100%?
12. Compare the arithmetic intensity of an N×N GEMM vs a GEMV. Which is closer to the roofline?
13. Why does prefill of a long prompt achieve higher MFU than decode?
14. How does FP8 change the roofline? Where does the ridge point move?
15. Estimate tokens/s for a 70B at batch 64 on one H100 (80 GB, 3.35 TB/s). State assumptions.
16. Why is the LM head a surprising fraction of decode time, and what do you do about it?
17. When does KV read exceed weight read in a decode step? At what batch for a 70B at 8K context?
18. Memory-bound or compute-bound: MoE decode at batch 256, top-8 of 256 experts?

#### B. KV cache and memory math (18)

1. Derive KV bytes/token for MHA, GQA and MLA. Work it out for a 70B: 80 layers, 8 KV heads, head_dim 128, bf16.
2. How many 8K-token conversations fit on four 80 GB GPUs? Account for weights first.
3. Why does paged KV waste at most one block per sequence? How do you choose block size?
4. Account for every gigabyte on a GPU running vLLM: weights, KV pool, activations, CUDA graphs, NCCL buffers.
5. What does `gpu_memory_utilization` control at startup? What happens at 0.98 vs 0.85?
6. Prefix-cache eviction: LRU by block or by request? What does a radix tree change?
7. FP8 KV cache: which tensors, which scales, what breaks first?
8. Why can key quantization be more sensitive than value quantization? How do you verify rather than assume?
9. Compute the KV footprint of a 1M-token request for a 70B GQA model. What must be offloaded?
10. How do sliding-window and hybrid attention change cache sizing over long sequences?
11. MLA: what exactly is stored, and how do absorbed weights change the arithmetic?
12. What is the memory cost of CUDA graphs at large batch, and why can they OOM you?
13. Why can a larger `max_model_len` reduce throughput even when requests are short?
14. Explain KV offload tiers (HBM -> DRAM -> SSD/remote). What workload makes each worthwhile?
15. How does copy-on-write sharing work for prefix sharing? When is a block shared vs copied?
16. Under preemption, compare recompute vs swap for KV. When is each right?
17. Is cross-request cache reuse safe with different sampling parameters? Why?
18. How would you measure the real prefix-cache hit rate in production?

#### C. Serving engines and PagedAttention (18)

1. Explain PagedAttention. What memory bottleneck does it solve vs naive reservation?
2. Trace a request through vLLM V1 from HTTP to streamed token: which process owns each step, and why is it split?
3. What does the block table map, and how does the attention kernel consume it?
4. SGLang radix cache vs block hashing: what does each optimize, and when does each win?
5. Continuous batching vs static batching: what changes in the scheduler loop?
6. What do `max_num_seqs`, `max_num_batched_tokens` and the chunked-prefill budget each control?
7. Why is there often a separate tokenizer process? Where does the frontend hide in the latency budget?
8. How does the engine handle a request that outgrows its KV blocks mid-decode?
9. What is the difference between scheduler and executor? Why the split?
10. What are the steps to add a new model architecture to a serving engine?
11. What is in-flight batching in TensorRT-LLM terms?
12. How do you profile a serving engine end to end? Which tools, in what order?
13. Where would a 5% throughput win come from in a mature engine, and how would you find it?
14. Multi-LoRA serving: how do adapters change scheduling and memory?
15. Structured outputs: how does grammar-constrained decoding interact with batching and masks?
16. What is the cost of a Python frontend at 10K req/s, and how would you fix it?
17. Speculative decoding integration: who runs the draft, and how do you batch verification?
18. How do you choose between two engines for a workload? Write the benchmark plan.

#### D. Scheduling, SLOs and admission (14)

1. Use Little's law: how many requests are in flight at 10 req/s with 2 s mean latency?
2. Explain the p99 TTFT knee at ~70% utilization.
3. Design SLO-aware admission control. What do you reject first?
4. Preempt by recompute or swap: choose under memory pressure and justify.
5. How do you prevent one tenant from degrading everyone's latency?
6. Interactive and batch classes share a fleet: design the priority scheme.
7. When do you batch, when do you disaggregate, when do you route elsewhere?
8. What is head-of-line blocking in an LLM server, and where does it appear?
9. How do you age requests to avoid starvation?
10. What metric drives autoscaling - and why is CPU utilization the wrong signal?
11. How do you size the queue for a target p99 TTFT?
12. What does a cold start cost, and how do you hide it?
13. Overload policy: queue, shed, downgrade model, or degrade quality? Design it.
14. How does speculative decoding change scheduler decisions?

#### E. Metrics and benchmarking (12)

1. Define TTFT, TPOT, ITL, end-to-end latency, throughput, goodput. Which does an SLO use?
2. Why does mean TPOT hide the problem? What does p99 ITL expose?
3. A 400-token response has how many ITL measurements? (399.)
4. Design a reproducible benchmark: workload, warmup, clock boundary, metric, SLO.
5. What are the four parts of a benchmark, and one mistake each part prevents?
6. How do you measure throughput fairly across engines?
7. Why is tokens/s a bad cross-model metric? What is better?
8. How do you benchmark agentic workloads (many short calls, long tool loops)?
9. What is your process for a tuning report? What do you put in it?
10. How do you A/B a model version in production without contaminating metrics?
11. What does MLPerf fix, and what does it leave out?
12. How do you measure cost per million tokens end to end?

#### F. Prefill, decode and disaggregation (14)

1. Why are prefill and decode different workloads? What resource does each stress?
2. Chunked prefill: how do you pick the token budget?
3. P/D disaggregation: what does it buy and what does it cost?
4. Estimate KV transfer time for 10 GiB at 25 GB/s payload. What else adds latency?
5. Should the decode worker pull KV directly from prefill, or should both sides use a buffer/storage tier?
6. What new failure modes appear when prefill and decode are separate pools?
7. How do you size the prefill pool vs the decode pool?
8. When is disaggregation a net loss?
9. How do you overlap KV transfer with compute?
10. What does a transfer engine like NIXL do, and why is one needed?
11. How does prefix caching interact with disaggregation?
12. Decode-heavy reasoning workloads: what layout do you choose?
13. Rack-scale systems where a whole rack is one NVLink domain: what changes?
14. How do you route requests in a disaggregated system?

#### G. Parallelism and distributed inference (18)

1. Explain tensor parallelism: what it splits, what it communicates, and when it wins.
2. Pipeline parallelism: why doesn't it reduce per-token decode latency at batch 1 while TP does?
3. Compare DP, TP, PP, EP and CP: what each splits, what each communicates, best use.
4. All-reduce volume for TP=8, hidden 8192, batch B, bf16. Compute it for one layer.
5. When do you prefer two TP=4 replicas over one TP=8 replica?
6. EP all-to-all: bytes per token for 256 experts, top-8, batch 256. Time on NVLink vs RDMA?
7. Why does TP stop scaling past a certain size? What breaks first?
8. What is context parallelism, and how does ring attention implement it?
9. Why is "TP within node, PP/EP across nodes" the common default?
10. Where do pipeline bubbles come from at inference, and how do you reduce them?
11. Compute the communication/compute ratio for TP=8 inside one NVLink domain.
12. How does MLA enable data-parallel attention with expert-parallel MoE?
13. How do you place a trillion-parameter MoE across racks?
14. Multi-node NCCL hang: what is your debugging procedure?
15. What does NCCL topology detection do, and when does it pick the wrong algorithm?
16. How do you overlap communication with compute in decode?
17. When does plain replication beat model parallelism?
18. What weight-sharding strategies exist for a model that does not fit on one GPU?

#### H. Mixture of experts (12)

1. How does the token router work? Top-k, capacity, shared experts.
2. Why must all experts stay resident in memory, and how does that shape batch size?
3. Explain EP dispatch/combine. What are the communication phases?
4. Why does MoE decode have low arithmetic intensity? What helps?
5. Router stabilization: z-loss, auxiliary-loss-free balancing. Why are they needed?
6. How does prefill MoE dispatch differ from decode MoE dispatch?
7. Expert imbalance: how do you detect hot experts and mitigate at serving time?
8. Grouped GEMM: why and how?
9. Token dropping vs dropless dispatch: trade-offs?
10. Compute FLOPs and bytes per token for a MoE decode step.
11. What do shared experts buy?
12. How do you benchmark a MoE serving stack fairly?

#### I. Attention and FlashAttention (14)

1. How do tiling and online softmax make FlashAttention exact?
2. What exactly does FlashAttention-2 change vs 1?
3. FlashAttention-3 on Hopper: which hardware features does it exploit, and how does FP8 error correction work?
4. Compare the IO complexity of standard vs flash attention.
5. Why is attention memory-bound in decode but denser in prefill?
6. Walk the online-softmax update: m, l, acc, rescaling.
7. How does causal masking hurt tiling efficiency? How do you balance blocks?
8. GQA inside the kernel: what must be loaded per query head group?
9. How does paged attention change the attention kernel's memory access pattern?
10. Sparse attention at serving time: how do you keep block selection cheap?
11. Hybrid sliding-window + full attention: how do you schedule it?
12. Write a decode attention kernel that consumes a KV page table.
13. What is attention's arithmetic intensity at batch 1 vs batch 256?
14. When can a hand-written attention kernel lose to a compiler baseline?

#### J. GPU architecture and memory hierarchy (16)

1. Given a kernel config, which resource caps occupancy: registers, shared memory, warps or blocks?
2. H100 SM budget: registers, shared memory, L2, HBM. Which is tightest for a big GEMM?
3. Explain coalescing. What does a misaligned load cost in sectors?
4. Warp divergence: what happens when half a warp takes the if branch?
5. Shared-memory bank conflicts: cause, detection, fix.
6. How do you hide memory latency? Warps, ILP, prefetch, async copies.
7. What is TMA, and what does it change about kernel design?
8. Tensor Core MMA shapes: what are they on Hopper and Blackwell?
9. Why is there a register-per-thread limit, and what does spilling cost?
10. L1 vs shared memory: how do you partition them?
11. What is a warp group, and why does it matter for WGMMA?
12. How does L2 behave under KV-heavy traffic? What thrashing patterns appear?
13. Why do CUDA graphs help at small batch, and what can't they capture?
14. When is higher occupancy slower?
15. HBM -> HBM3e -> HBM4: what is the bandwidth/capacity trajectory?
16. What does a kernel launch cost, and when does launch overhead dominate?

#### K. CUDA and Triton kernels (22)

1. Write a tiled GEMM in CUDA, then optimize it: shared memory, register blocking, vector loads, tensor cores.
2. Implement fused softmax with online rescaling.
3. Write a decode GEMV and reach half of HBM bandwidth. What limits you?
4. Implement top-k/top-p sampling on GPU for batch 256 over a 200K vocab without sorting.
5. Write a fused RMSNorm.
6. Implement a reduction and a prefix scan; explain determinism.
7. Write a Triton attention kernel with causal masking.
8. MoE token sort: from router logits to grouped-GEMM input.
9. A kernel reads one field from an array of structs and runs at a fraction of expected bandwidth. Diagnose and fix.
10. How many sectors does this load touch? (Given an indexing expression.)
11. Write a warp-level reduction without shuffle bugs.
12. Explain `__syncthreads` hazards in a double-buffered kernel.
13. Write an async-copy pipeline (cp.async / TMA) for a GEMM.
14. Profile a kernel in Nsight Compute: memory throughput, occupancy, stalls. Diagnose before optimizing.
15. What does `ncu` tell you that `nsys` doesn't?
16. Write softmax for rows longer than shared memory.
17. Implement a KV-cache write kernel for paged storage.
18. Write a quantize + dequant-matmul in Triton.
19. Fuse RoPE into attention. What breaks?
20. Write a split-K GEMM and explain when it wins.
21. Debug a race condition in a multi-block kernel.
22. Why are `float4` vectorized loads faster, and when can't you use them?

#### L. Quantization and numerics (18)

1. What is the largest finite FP8 E4M3 value, and why is it not what people expect? (448.)
2. E4M3 vs E5M2: where is each used and why?
3. Compare GPTQ and AWQ: what problem does each solve?
4. SmoothQuant: derive the smoothing scale. Why is it mathematically equivalent?
5. Choose by bottleneck: when does weight-only INT4 help, when does W8A8?
6. Why is FP8 the default on newer accelerators? What does the hardware implement natively?
7. NVFP4 vs MXFP4: block sizes, scale formats, accuracy.
8. QAT vs PTQ for serving: when is each justified?
9. KV-cache quantization: which tensor, which granularity, how do you evaluate it?
10. Per-tensor vs per-channel vs per-group scales: accuracy and kernel implications.
11. Why do outliers matter? Explain emergent outlier features.
12. Rotation-based methods: why does a Hadamard transform help?
13. How do you evaluate a quantized model beyond perplexity?
14. What is batch invariance, and why do logits change with batch size?
15. How do you make a kernel deterministic? What does it cost?
16. Where does dequantization overhead sit in the roofline?
17. What kernel do you need to serve W4A16 efficiently?
18. Calibration data: how much, what kind, and what goes wrong with the wrong data?

#### M. Speculative decoding (14)

1. Derive the acceptance rule min(1, p/q) and the residual distribution. Why is the output distribution exact?
2. Expected tokens per pass with acceptance 0.6 and 4 drafts? ((1-0.6^5)/0.4 ≈ 2.3.)
3. Why does 70% acceptance cap you near 2×?
4. When does speculative decoding hurt? (Large batch, low acceptance, expensive draft, KV pressure.)
5. Draft model vs Medusa heads vs EAGLE: trade-offs.
6. How do you choose K (drafts per step)?
7. Speculation inside continuous batching: how do you verify a tree across requests?
8. Does speculation change output quality? Prove it.
9. How does acceptance vary by domain (code, boilerplate, reasoning, creative)?
10. What is the memory cost of a draft model, and how does it interact with KV?
11. How do you measure the true end-to-end win?
12. Can the draft reuse the target's KV? When?
13. Speculative decoding with structured outputs: is it legal?
14. How does speculation interact with long reasoning traces?

#### N. Reasoning models and test-time compute at serving time (12)

1. Why are reasoning models decode-dominated? How does that change scheduling?
2. KV capacity planning for 30K-token outputs.
3. How do you handle pause/resume and multi-turn reasoning with prefix caching?
4. Budget forcing at serving time: truncate or extend - how?
5. How do you route between a cheap and an expensive model with a thinking budget?
6. What does a reasoning model do to your p99 latency SLO, and how do you price it?
7. Streaming a 30K-token chain of thought: what UX and infra problems appear?
8. Speculative decoding on reasoning: when does it pay?
9. How do you cache and reuse long prefixes across user turns safely?
10. Early-exit or draft for reasoning: what are the risks?
11. How do you estimate the cost of one reasoning request before running it?
12. What is your admission policy when the queue is full of 30K-output requests?

#### O. RL inference (10)

1. What is trainer/inference logprob mismatch, and where does it come from?
2. How do MoE routers worsen mismatch, and what is routing replay?
3. Weight resharding: from training layout to inference layout - what moves?
4. Async rollouts: how do you keep the policy consistent while weights update?
5. Speculative decoding inside rollouts: help or hurt?
6. How do you size the rollout fleet vs the trainer?
7. What is a hybrid engine, and what does it share?
8. Reward pipeline: where does it run, what are the failure modes?
9. How do you detect a stale-policy bug in RL training?
10. Which metrics tell you the rollout engine is the bottleneck?

#### P. Retrieval, RAG, deep research and agents (26)

1. Chunking: strategies, sizes, overlaps. What goes wrong with fixed-size chunks?
2. BM25 vs dense: when does lexical win?
3. Hybrid fusion: rank fusion or score fusion? How do you tune weights?
4. Reranker: cross-encoder vs late interaction. Where in the pipeline?
5. HNSW: build vs search, ef_search, recall vs latency. How do you measure recall without ground truth?
6. IVF/PQ: what do you trade?
7. Filtered ANN: why does metadata filtering hurt recall, and what do you do?
8. Retrieval eval: recall@k, MRR, nDCG. When does each mislead?
9. Generation eval: faithfulness, groundedness, citation accuracy, answer relevance. Which require an LLM judge?
10. How do you calibrate an LLM judge against humans?
11. Agentic RAG vs single-shot retrieval: when is each right?
12. Multi-hop: how does the agent reformulate queries? What stops runaway loops?
13. Deep-research agent: architecture, sub-agents, parallel search, synthesis, verification.
14. How do you evaluate a deep-research agent end to end? What are the failure modes?
15. Hallucinated citations: how do you detect them at serving time?
16. Context blow-up: how do you compress or summarize retrieved evidence?
17. Freshness: how do you keep an index current without full reindexing?
18. How do you train a search agent with RL? Reward shaping, tool budget, degenerate policies.
19. Reward hacking in agentic RL: examples and countermeasures.
20. Tool-calling schema design: errors, retries, pagination, partial results, 300 tools.
21. What does MCP standardize?
22. Agent memory: short-term, long-term, episodic. What do you store?
23. Agent evals: trajectory vs outcome vs LLM judge. Which for what?
24. Prompt injection: threats and defenses for a browsing agent.
25. Multi-agent vs single-agent: coordination costs.
26. How do you keep latency acceptable across 10 sequential tool calls?

#### Q. System design prompts (18)

1. Design an inference platform serving 100K req/s of an 8B model.
2. Design a multi-tenant inference service with priority queues and rate limits.
3. Design serving for a 200K-token-context model.
4. Design a streaming server with backpressure for slow consumers.
5. Size a fleet for a 70B chat API at 200 req/s with p99 TTFT < 1 s and TPOT < 50 ms.
6. Design a 300 ms voice-assistant pipeline.
7. Design a cost-aware router between a small and a large model at 90% accuracy.
8. Design a 1M-token agent with pause/resume.
9. Design an offline batch inference pipeline.
10. Design multi-region failover for an LLM API.
11. Design canary rollout of a new model version.
12. Design observability for a GPU fleet.
13. Design a token-based rate limiter.
14. Design a prefix-aware router for agent traffic.
15. Design a KV-cache sharing tier across replicas.
16. Design a fine-tuning + serving platform for many adapters.
17. Design an eval platform for agents.
18. Design a RAG service over 100B documents with sub-second latency.

#### R. Coding challenges (18)

1. Implement KV-cached attention.
2. Implement a paged-attention block allocator: allocate, append, free, share.
3. Implement a continuous-batching scheduler loop.
4. Implement top-k/top-p/min-p sampling without sorting.
5. Implement INT4 packing + dequantized matmul.
6. Implement online softmax.
7. Simulate ring all-reduce.
8. Implement beam search over paged KV.
9. Implement a speculative verifier.
10. Implement a thread-safe LRU prefix cache.
11. Implement a token-based rate limiter: per key, refill over time, handle requests larger than the remaining budget.
12. Implement a GPU node drain + pod bin-packing rescheduler.
13. Detect a cycle in a pod dependency graph.
14. Implement a crash-consistent single-server store.
15. Parse S-expressions in one pass.
16. Implement a resumable iterator.
17. Implement a spreadsheet with cell dependencies.
18. Implement a malloc/free allocator.

### 10.3 The inference system design framework

For any "design an LLM serving system" prompt, walk this script:

1. **Requirements and SLOs.** Traffic (req/s, input/output token distributions), latency targets (p99 TTFT, p99 TPOT/ITL, end-to-end), availability, tenants, model sizes, cost target. State assumptions explicitly.
2. **Capacity math.** Tokens/s per replica from the roofline; KV bytes/token; max concurrent sequences = KV pool / per-seq KV; replicas for headroom; price per million tokens from GPU-hours.
3. **Architecture.** Frontend (auth, routing, rate limits, tokenizer, detokenizer) -> scheduler (admission, queueing, priority) -> engine (continuous batching, chunked prefill, paged KV, prefix cache) -> workers (TP/PP/EP layout) -> KV tiers (HBM -> DRAM -> SSD/remote). Consider P/D disaggregation if TTFT and ITL conflict badly.
4. **Scaling and reliability.** Autoscale on queue depth x KV pressure (not CPU), cold starts, model rollout/canary, multi-region failover, backpressure, circuit breaking, tenant fairness.
5. **Failure modes.** OOM under long prompts, KV fragmentation, thundering herd, noisy neighbor, degraded NIC, engine crash mid-decode, cache stampede.
6. **Measurement.** Define TTFT/TPOT/goodput, build a reproducible benchmark (workload, warmup, SLO, metric), and a tuning report.

### 10.4 The arithmetic you must do cold

- FLOPs per token ≈ 2N (dense forward), N = params. Prefill ≈ 2N × prompt tokens. Decode ≈ 2N per token.
- Decode bytes per step ≈ weight bytes + KV bytes × batch. Arithmetic intensity ≈ batch (roughly) vs the GPU's ridge point (hundreds of FLOPs/byte) - hence memory-bound at small batch.
- KV bytes/token = 2 × layers × KV heads × head_dim × bytes per element (MHA: KV heads = attention heads; GQA divides; MLA stores a compressed latent + RoPE part).
- Latency floor for one decode step ≈ (weights + KV) / HBM bandwidth. H100: ~3.35 TB/s, 80 GB; B200: ~8 TB/s HBM3e, ~192 GB.
- Little's law: L = λW - size KV pools and queues with it.
- Capacity: tokens/s ≈ batch / step time; fleet = target tokens/s ÷ per-replica tokens/s, plus SLO headroom.
- Cost per million tokens = (GPU $/hour ÷ 3600) × (1M ÷ tokens/s per $ of hardware).

### 10.5 Round-specific prep

**Kernel round**
1. GPU Puzzles -> Triton tutorials -> Triton Puzzles (2-3 weekends).
2. Read Boehm's matmul tutorial and implement each step yourself.
3. Timed LeetGPU problems, explaining coalescing, tiling, occupancy out loud.
4. Read the FlashAttention forward kernel and reimplement a simplified version.
5. Profile one kernel in Nsight Compute: find the bottleneck, fix it, report before/after.

**ML coding round**
- Deep-ML problems: attention, softmax, k-means, backprop from scratch.
- Write a KV-cached attention forward in PyTorch, then a paged version.
- Implement sampling (top-k, top-p, min-p) without sorting.
- Implement an INT4 quantized matmul.
- Time and profile your own code; always bring tests.

**Deep research round**
- Sketch a deep-research agent: planner -> query decomposition -> retrieval/tool calls -> reflection -> synthesis with citations -> verification.
- Know the failure modes: hallucinated citations, stale index, retrieval misses, context blow-up, reward hacking in RL-trained agents.
- Know the evals: GAIA, BrowseComp, Humanity's Last Exam, FRAMES, custom nDCG/recall suites.
- Bring one shipped agentic project with numbers.

### 10.6 Behavioral and values

Prepare 6-8 STAR stories: a hard performance win with numbers, a production incident, a disagreement, a failure, mentoring, ambiguity, and a safety/ethics call. Then form honest, specific views on AI risk and deployment - values rounds reward substance, not rehearsed lines. Expect at least one "why this mission" conversation and one "tell me about a time" round.

### 10.7 Six-week interview plan

| Week | Focus |
|---|---|
| 1 | Roofline + inference physics; read FlashAttention-1 and PagedAttention; do all of [[#10.4 The arithmetic you must do cold]] on paper |
| 2 | Serving engines: vLLM anatomy post, SGLang, Sarathi/DistServe/Mooncake; trace a request end to end in vLLM source |
| 3 | Kernels: GPU Puzzles, Triton attention, one Nsight profile with a fix |
| 4 | Distributed/MoE/quantization: frontier MoE report, MegaScale-Infer, FP8/FP4 papers; sketch EP/TP layouts |
| 5 | System design drills: 3 designs from [[#10.3 The inference system design framework]], whiteboarded and timed |
| 6 | Mock interviews + company-specific rounds (values, presentations), plus 2 timed coding builds |

### 10.8 Prep resources and question collections

**Question collections used for [[#10.2 The question bank]]**

| Resource | Link |
|---|---|
| Inference interview questions by topic | [inferenceinterviews.com/inference-interview-questions](https://inferenceinterviews.com/inference-interview-questions) |
| StaffML - 9,530 ML-systems interview questions across 87 topics | [mlsysbook.ai/staffml/welcome](https://mlsysbook.ai/staffml/welcome/) |
| 97 LLM inference interview questions | [techprep.app/blog/llm-inference-interview-questions](https://techprep.app/blog/llm-inference-interview-questions) |
| 76 inference/serving/production questions | [llmprep.dev/topics/inference-serving-and-production](https://llmprep.dev/topics/inference-serving-and-production) |
| 55 LLM inference and serving questions | [cloudsoftsol.com/blog/llm-inference-serving-interview-questions](https://cloudsoftsol.com/blog/llm-inference-serving-interview-questions) |
| 50 must-know inference questions | [aiengineeringinsider.substack.com](https://aiengineeringinsider.substack.com/p/you-should-never-walk-into-an-inference) |
| vLLM / PagedAttention questions | [techinterview.net](https://www.techinterview.net/questions/vllm-inference-engine-interview-questions) · [prachub.com](https://prachub.com/resources/vllm-interview-questions-2026-pagedattention-continuous-batching-kv-cache-and-production-serving) |
| Multi-GPU serving questions | [inferenceacademy.com/interview-questions/multi-gpu-serving](https://inferenceacademy.com/interview-questions/multi-gpu-serving) |
| KV cache questions | [inferenceacademy.com/interview-questions/kv-cache](https://inferenceacademy.com/interview-questions/kv-cache) |
| MoE questions | [inferenceacademy.com/interview-questions/mixture-of-experts](https://inferenceacademy.com/interview-questions/mixture-of-experts) |
| Speculative decoding questions | [inferenceacademy.com/interview-questions/speculative-decoding](https://inferenceacademy.com/interview-questions/speculative-decoding) |
| Benchmarking questions | [inferenceacademy.com/interview-questions/benchmarking](https://inferenceacademy.com/interview-questions/benchmarking) |
| Inference engineering question set (part 8) | [systemdesign.academy/inference-engineering/part-8/interview-questions](https://systemdesign.academy/inference-engineering/part-8/interview-questions) |
| LLM inference questions with worked numbers | [systemdesign.academy/llm-inference-interview-questions](https://systemdesign.academy/llm-inference-interview-questions) |
| CUDA/GPU question collections | [techinterview.net](https://www.techinterview.net/questions/cuda-gpu-computing-interview-questions) · [supraj.dev/interview/cuda](https://supraj.dev/interview/cuda) · [datainterview.com](https://datainterview.com/blog/cuda-interview-questions) |
| Quantization question bank | [skillumen.com/question-bank/quantization.html](https://skillumen.com/question-bank/quantization.html) |
| FlashAttention questions | [prachub.com](https://prachub.com/resources/flashattention-interview-questions-io-complexity-tiling-and-numerical-stability) |
| LLM inference optimization questions | [prachub.com](https://prachub.com/resources/llm-inference-optimization-interview-questions-quantization-batching-kv-cache-and-latency) |
| Distributed training/inference questions | [prachub.com](https://prachub.com/resources/distributed-training-interview-questions-parallelism-allreduce-checkpoints-and-failures) · [inferenceinterviews.com/practice/distributed-inference](https://inferenceinterviews.com/practice/distributed-inference) |
| Agent interview questions (114) | [github.com/landedjobs/ai-agent-interview-questions](https://github.com/landedjobs/ai-agent-interview-questions) |
| AI engineer interview questions | [github.com/ombharatiya/AI-Engineer-Interview-Questions](https://github.com/ombharatiya/AI-Engineer-Interview-Questions) |
| RAG evaluation questions | [aiiqlabs.com](https://aiiqlabs.com/interview-preparation/rag-interview-questions/evaluation) · [qaskills.sh](https://qaskills.sh/blog/rag-evaluation-interview-questions) |
| RAG interview questions | [analyticsvidhya.com](https://www.analyticsvidhya.com/blog/2026/02/rag-interview-questions-and-answers/) |
| Deep research RAG question bank | [github.com/ather-techie/rag-interview-system](https://github.com/ather-techie/rag-interview-system/blob/main/02_interview_bank/43-deep-research-rag.md) |

**Interview-prep material**

| Resource | Link | Use |
|---|---|---|
| Skills roadmap | [inferenceinterviews.com/guide/inference-engineer-skills-roadmap](https://inferenceinterviews.com/guide/inference-engineer-skills-roadmap) | Gap analysis |
| Interview process guide | [inferenceinterviews.com/guide/inference-engineer-interview-process](https://inferenceinterviews.com/guide/inference-engineer-interview-process) | Loop expectations |
| Salary guide | [inferenceinterviews.com/guide/inference-engineer-salary](https://inferenceinterviews.com/guide/inference-engineer-salary) | Posted bands compiled by role |
| LLM inference interview themes | [trueinterview.io](https://trueinterview.io/study/llm-inference-interview-questions-kv-cache-batching-gpus) | Reported question themes |
| AI inference infrastructure prep | [techinterview.org](https://www.techinterview.org/post/3233475331/ai-inference-infrastructure-interview-prep-2026-vllm-triton) | Canonical topics + design |
| Senior LLM inference interview | [aiengineeringinsider.substack.com](https://aiengineeringinsider.substack.com/p/inference-serving-senior-llm-inference) | Senior expectations |
| ML interviews book | [huyenchip.com/ml-interviews-book](https://huyenchip.com/ml-interviews-book) | Frameworks + bank |
| ML interview repo | [github.com/alirezadir/Machine-Learning-Interviews](https://github.com/alirezadir/Machine-Learning-Interviews) | Role-specific banks |
| ML system design course | [bytebytego.com](https://bytebytego.com/courses/machine-learning-system-design-interview) | Structured framework |
| Hello Interview | [hellointerview.com](https://www.hellointerview.com) | System design + AI guides |
| System Design Primer | [github.com/donnemartin/system-design-primer](https://github.com/donnemartin/system-design-primer) | Distributed fundamentals |
| ML systems design repo | [github.com/chiphuyen/machine-learning-systems-design](https://github.com/chiphuyen/machine-learning-systems-design) | Design-round framework |
| LLM system design framework | [tensortonic.com/guides/llm-system-design-interview](https://www.tensortonic.com/guides/llm-system-design-interview) | 8-step structure |
| LLM serving walkthrough | [calm.rocks](https://calm.rocks/resources/prepare-interview/system-design/llm-serving-walkthrough) | End-to-end design |
| ML infra interview notes | [yuan-meng.com](https://www.yuan-meng.com/posts/ml_infra_interviews/) | Component design practice |
| Design an LLM inference platform | [tieroneprep.com](https://tieroneprep.com/questions/design-an-llm-inference-platform) | Timed drill |
| Deep-ML | [deep-ml.com](https://www.deep-ml.com) | ML coding drills |
| NeetCode | [neetcode.io](https://neetcode.io) | Coding patterns |
| Pramp | [pramp.com](https://www.pramp.com) | Free peer mocks |
| interviewing.io | [interviewing.io](https://www.interviewing.io) | Paid mocks |
| Exponent | [tryexponent.com](https://tryexponent.com) | Mock loops |
| Kernel interview set | [leetgpu.com](https://leetgpu.com) · [gpu-mode lectures](https://github.com/gpu-mode/lectures) · [Boehm](https://siboehm.com/articles/22/CUDA-MMM) | GPU rounds |

---

## Communities and staying current

| Community | Link | Why |
|---|---|---|
| GPU MODE Discord | [discord invite](https://discord.com/servers/gpu-mode-1189498204333543425) · [gpumode.com](https://www.gpumode.com) | Kernel engineering hub: lectures, competitions, paper reading |
| vLLM Slack | [slack.vllm.ai](https://slack.vllm.ai) | Dev + user help for vLLM |
| SGLang Discord | [discord.gg/CJQqYws2JU](https://discord.gg/CJQqYws2JU) | SGLang development |
| Open research collective Discord | [discord.gg/eleutherai](https://discord.gg/eleutherai) | Open research, high signal |
| PyTorch Discord | [discord.gg/pytorch](https://discord.gg/pytorch) | Framework and kernel help |
| r/LocalLLaMA | [reddit.com/r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA) | Practical tips and gossip; noisy for fundamentals |
| MLSys | [mlsys.org](https://mlsys.org) | The conference where serving work is published |

To stay current: follow the vLLM/SGLang project blogs, the GPU vendor technical blog, the industry hardware analysis newsletters, and skim the arXiv cs.DC/cs.LG firehose plus new MLSys/OSDI proceedings each cycle.

---

## Caveats and data quality

- **Compensation**: posted bands are base salary for reqs spanning multiple levels; aggregator medians are self-reported across all SWE and not inference-specific; private equity is illiquid. Treat all numbers as negotiation starting points.
- **Interview loops**: publicly documented formats exist for only some employers; many round sequences come from third-party reconstructions, not official publications. Verify the loop with your recruiter.
- **Question banks** are collected from public collections and prep sites that are often *modeled* on loops rather than leaked verbatim - they are calibrated practice sets, not ground truth.
- **Resource links** were checked during the research passes on 2026-12-17; bot-blocked pages (paywalled bookstores, some coding sites) may behave differently from a browser.
- **2027 SOTA**: several 2026 papers are recent preprints and less battle-tested than the classics; the watchlist flags them separately. Anything time-sensitive should be re-verified.

> [!success] How to know you are ready
> You can derive the KV-cache size of a 70B from its config on a whiteboard, predict its decode latency floor on an H100 within 20%, explain what a scheduler does between two tokens, write a working Triton attention kernel, defend one paper from the must-read list under questioning, and present one shipped project with a number that improved because of you.