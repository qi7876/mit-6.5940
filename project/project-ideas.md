# EfficientML.ai Project Ideas

**Contact:** efficientml-staff@mit.edu

Feel free to select from the below projects, or propose your own projects. Team: 3-5 students.

## Project 1: Efficient Video Understanding

**Contact:** David Chaudhari, Dasong Gao

The explosive growth in video streaming gives rise to challenges on performing video understanding at high accuracy and low computation cost. Conventional 2D CNNs are computationally cheap but cannot capture temporal relationships; 3D CNN based methods can achieve good performance but are computationally intensive, making it expensive to deploy. Temporal Shift Module (TSM) is a method that enjoys both high efficiency and high performance. TSM shifts part of the channels along the temporal dimension, thus facilitating information exchange among neighboring frames. It can be inserted into 2D CNNs to achieve temporal modeling at zero computation and zero parameters. It can also run in an online manner for processing streaming videos. A demo is to use TSM for hand gesture recognition.

A few potential project ideas to extend the TSM online demo:

- The online demo is based on MobileNetV2 backbone. It would be interesting to see how changing backbones affects the accuracy of the model.
- The demo model is trained on the Jester dataset. Feel free to try out other video datasets/tasks for your project (e.g., fall detection in healthcare).

## Project 2: Efficient Image Editing

During image editing, existing deep generative models tend to re-synthesize the entire output from scratch, including the unedited regions. This leads to a significant waste of computation, especially for minor editing operations. SIGE is a sparse engine that accelerates image editing by caching and reusing the feature maps of the original image to generate only the edited regions.

A potential project idea would be to integrate SIGE with the latest Stable Diffusion XL (SDXL) and assess the performance enhancement. While SIGE is compatible with Stable Diffusion 1.4, SDXL boasts fewer stages but incorporates a greater number of attention blocks and computational capacity. It's anticipated that with SDXL, SIGE might achieve even more significant speed improvements.

- **Procedure:**
  - Replace Stable Diffusion 1.4 model description with SDXL description.
  - Adapt diffusion SDXL model to SIGE codebase.
  - Replace the corresponding SDXL module with SIGE wrapped module.
  - Measure the corresponding speedup with SIGE's examples.

## Project 3: Efficient Segment Anything (EfficientViT-SAM)

**Contact:** Zhuoyang Zhang, Dasong Gao

Segment Anything Model (SAM) enables promptable segmentation: users can specify an object with points or a bounding box and obtain its mask, including for objects outside its training distribution. However, its expensive image encoder makes deployment challenging for interactive applications and devices with limited resources. EfficientViT-SAM replaces this encoder with an efficient vision transformer while retaining SAM's prompt encoder and mask decoder architecture. Its multi-scale linear attention combines global context with local feature extraction using hardware-friendly operations. The result is a strong accuracy–efficiency trade-off. EfficientViT-SAM-L2 achieves 46.6 COCO mask AP versus SAM-ViT-H's 46.5, while increasing throughput from 11 to 538 images/s—a 48.9× improvement.

- **Related paper:** <https://arxiv.org/abs/2402.05008>
- **Related codebase:** <https://github.com/mit-han-lab/efficientvit>

**Potential Projects:**

- **Deploy EfficientViT-SAM on smartphones.** Explore running EfficientViT-SAM directly on mobile devices, such as iOS or Android phones, to enable interactive segmentation without cloud processing. Investigate model conversion, quantization, and hardware acceleration to improve latency and memory efficiency while preserving segmentation quality. Build a mobile demo that illustrates a useful application.
- **Distill stronger segmentation models into EfficientViT-SAM.** Can newer models such as [SAM 3](https://github.com/facebookresearch/sam3) help improve EfficientViT-SAM while retaining its efficiency? Explore transferring segmentation quality, robustness, or selected capabilities through knowledge distillation or teacher-generated annotations. Students may focus on a specific domain or capability and investigate the trade-off between accuracy and computational cost. Transferring capabilities such as text-prompted segmentation may require extending the student architecture.
- **Build efficient agent workflows with EfficientViT-SAM.** Integrate EfficientViT-SAM as a visual tool that an agent can use to complete meaningful tasks, such as image analysis, interactive editing, or visual memory retrieval. Explore how the agent should invoke segmentation, use its outputs, and reuse intermediate results. Evaluate whether the resulting workflow improves task success or reduces end-to-end latency and computational cost compared with a suitable baseline.

## Project 4: FastComposer (Tuning-Free Multi-Subject Image Generation with Localized Attention)

**Contact:** David Chaudhari

Diffusion models excel at text-to-image generation, especially in subject-driven generation for personalized images. However, existing methods are inefficient due to the subject-specific fine-tuning, which is computationally intensive and hampers efficient deployment. Moreover, existing methods struggle with multi-subject generation as they often blend features among subjects. We present FastComposer which enables efficient, personalized, multi-subject text-to-image generation without fine-tuning. FastComposer uses subject embeddings extracted by an image encoder to augment the generic text conditioning in diffusion models, enabling personalized image generation based on subject images and textual instructions with only forward passes.

A few potential project ideas to extend FastComposer:

- While FastComposer excels at generating subject-specific images based solely on textual instructions, this method doesn't offer optimal control. By integrating FastComposer with ControlNet, we can enhance the precision of the image generation process, allowing for more detailed and nuanced control over the creation of subject-specific images.

- **Demo:** <https://fastcomposer.hanlab.ai/>
- **Related paper:** <https://arxiv.org/pdf/2305.10431.pdf>
- **Related codebase:** <https://github.com/mit-han-lab/fastcomposer>

## Project 5: Large Language Model Quantization and Serving

**Contact:** Supriya Lall

Large language models (LLMs) have enabled many applications, but their high memory and computational costs make deployment expensive. Quantization reduces the numerical precision of model weights, activations, and KV caches, offering opportunities to reduce memory usage and accelerate inference. However, lower precision can introduce quantization errors, and achieving practical speedups requires efficient system implementations. Exploring the trade-off between model accuracy and inference efficiency is an important direction for low-cost LLM deployment.

A few potential project ideas:

- **W4A4 Quantization:** Explore 4-bit group quantization for both weights and activations, using AWQ and SmoothQuant as starting points. Try evaluating quantized Llama models on WikiText-2 and minimizing the perplexity gap relative to FP16 models.
- **Mixed-Precision Quantization:** Explore using FP16 to protect salient weight channels and activation outliers, while quantizing the remaining values to 4 bits. It would be interesting to investigate how different precision allocations affect model accuracy and efficiency.
- **Online LLM Serving:** QServe provides an efficient batched generation system. In real-world applications, building online real-time serving systems is also very important. The target of this project is to utilize existing QServe frontend and backend functionalities and extend it to a well-optimized online serving system. The final objective is to build an online Gradio demo that can serve QServe-quantized W4A8KV4 LLMs.

- **Related papers:** [AWQ](https://arxiv.org/abs/2306.00978), [SmoothQuant](https://arxiv.org/abs/2211.10438), [QServe](https://arxiv.org/abs/2405.04532)

## Project 6: Efficient Streaming Language Models with Attention Sinks (StreamingLLM)

**Contact:** Ruidong Wu, Supriya Lall

Deploying Large Language Models (LLMs) in streaming applications such as multi-round dialogue, where long interactions are expected, is urgently needed. We develop StreamingLLM, an efficient framework that enables LLMs trained with a finite length attention window to generalize to infinite sequence lengths without any fine-tuning.

A few potential ideas to extend StreamingLLM:

- **Retrieval-Augmented StreamingLLM:** One of the limitations of StreamingLLM is its inability to attend to tokens that have been evicted, leading to a potential memory lapse of items outside the current attention window (<https://github.com/mit-han-lab/streaming-llm#faq>). An exciting extension would be the integration of StreamingLLM with the Retrieval-Augmented Generation (RAG) framework, such as LlamaIndex. This would allow the model to intelligently fetch evicted information back into the current context window. The outcome will be an LLM that not only produces infinitely coherent text but also retains access to past information and databases.
  - Potential Evaluation Strategies: Long document Question Answering (QA) or summarization (opt for either or explore both).
- **Persistent Daily Assistant:** Leveraging StreamingLLM, a logical application would be the creation of a continuous chatbot. How about developing a persistent daily assistant based on StreamingLLMs? This assistant could assist users with routine tasks, ranging from email management and analysis to weather updates and more.

- **Demo:** [StreamingLLM Demo](https://youtu.be/UgDcZ3rvRPg?si=4ygMVRAp8xLCZIPn)
- **Related paper:** <https://arxiv.org/abs/2309.17453>
- **Related codebase:** <https://github.com/mit-han-lab/streaming-llm>

## Project 7: DuoAttention for Visual Language Model Acceleration

**Contact:** Dasong Gao

**Overview:**

Deploying large language models (LLMs) for long-context tasks faces significant computational and memory limitations, especially when dealing with the caching of Key and Value (KV) states across multiple attention heads. These challenges are even more critical in visual-language models, where the computational and memory demands are typically higher due to multimodal input processing.

In this project, we will explore DuoAttention, a novel framework that reduces memory and computational overhead in LLMs by selectively applying full KV caching only to certain "Retrieval Heads," which are crucial for processing long contexts. Other "Streaming Heads," responsible for managing recent tokens and attention sinks, will employ a lightweight constant-length KV cache. This approach maintains long-context processing capabilities while improving memory efficiency and accelerating inference.

Our goal is to extend DuoAttention from language models to multimodal visual-language models (VLMs). Specifically, we aim to apply DuoAttention to a Visual Language Model such as LLaVa and VILA, optimizing the handling of long-context visual and text-based information. By doing so, we hope to significantly reduce the memory and latency overhead during inference without compromising performance.

**Potential Applications:**

1. **Long-Context Visual Question Answering (VQA):** Deploy DuoAttention-accelerated VLMs to handle multi-step VQA tasks where both long textual and visual contexts need to be processed efficiently.
2. **Video Question Answering (VideoQA):** Apply DuoAttention to video question-answering tasks where both the visual context (spanning multiple frames or shots) and corresponding text need to be analyzed over long sequences. This allows the model to efficiently process long-duration videos while retaining key information from earlier scenes, enabling it to answer questions about events or objects introduced at different points in the video. DuoAttention will help reduce the memory and processing overhead of handling such long video contexts while maintaining high accuracy.

- **Demo:** <https://youtu.be/tyTkZOqKt6U>
- **Related paper:** <https://arxiv.org/abs/2410.10819>
- **Related codebase:** <https://github.com/mit-han-lab/duo-attention>

## Project 8: Deploy HART on Laptop

**Contact:** Supriya Lall, Ruidong Wu

**Overview:** We introduce Hybrid Autoregressive Transformer (HART), an autoregressive (AR) visual generation model capable of directly generating 1024×1024 images, rivaling diffusion models in image generation quality. Existing AR models face limitations due to the poor image reconstruction quality of their discrete tokenizers and the prohibitive training costs associated with generating 1024px images. To address these challenges, we present the hybrid tokenizer, which decomposes the continuous latents from the autoencoder into two components: discrete tokens representing the big picture and continuous tokens representing the residual components that cannot be represented by the discrete tokens. The discrete component is modeled by a scalable-resolution discrete AR model, while the continuous component is learned with a lightweight residual diffusion module with only 37M parameters. Compared with the discrete-only VAR tokenizer, our hybrid approach improves reconstruction FID from 2.11 to 0.30 on MJHQ-30K, leading to a 31% generation FID improvement from 7.85 to 5.38. HART also outperforms state-of-the-art diffusion models in both FID and CLIP score, with 4.5-7.7× higher throughput and 6.9-13.4× lower MACs.

- **Demo:** <https://hart.mit.edu>
- **Paper:** <https://arxiv.org/abs/2410.10812>
- **Project:** <https://hanlab.mit.edu/projects/hart>
- **GitHub:** <https://github.com/mit-han-lab/hart>

Our goal is to deploy HART on MacBook. The provided open source implementation deploys HART on laptops with NVIDIA GPUs, but it has not supported model deployment on MacBook GPUs yet. The goal of this project is to deploy and optimize HART on MacBooks. The PyTorch MPS backend and Apple's MLX framework can be great references for this project.

## Project 9: Sparse Self-Speculative Decoding for Reasoning Models (SparseSpec)

**Contact:** Jiaming Tang, Ruidong Wu

Reasoning models such as DeepSeek-R1 generate tens of thousands of tokens of chain-of-thought, which makes batch inference memory-bound: every decoding step must load the entire KV cache, and attention can account for over 70% of the end-to-end latency. Speculative decoding reduces this memory traffic losslessly, but existing methods either require training a separate draft model or produce inaccurate drafts for the highly dynamic contexts of reasoning. SparseSpec uses the same model as both the draft and the target: drafting uses PillarAttn, a dynamic sparse attention that selects critical tokens by reusing the exact attention scores computed during verification, while verification uses full attention. Co-designed with a unified batch scheduler, delayed verification, and dynamic KV cache offloading, SparseSpec achieves up to 2.13× higher throughput than vLLM on AIME, OlympiadBench, and LiveCodeBench without any additional training.

- **Related paper:** <https://proceedings.mlsys.org/paper_files/paper/2026/hash/66a026c0d17040889b50f0dfa650e5e0-Abstract-Conference.html>
- **Related codebase:** <https://github.com/sspec-project/SparseSpec>

**Potential Projects:**

- **Accelerate RL rollouts with SparseSpec.** RL post-training of reasoning models spends most of its time generating long rollouts—exactly the memory-bound workload SparseSpec targets. Because SparseSpec is training-free and lossless, it can speed up rollouts without changing the RL algorithm, and unlike draft-model methods such as EAGLE-3, it has no separate drafter that goes stale as the policy is updated. Explore integrating SparseSpec into the rollout stage of an RL framework such as verl, or into a simple GRPO loop with small models such as Qwen3-1.7B. Measure rollout throughput and end-to-end training time, and verify that the training curves match the baseline.
- **Adapt speculation to each request.** SparseSpec uses a fixed draft length (`k = 8`) and sparsity ratio (5%) for all requests, but the best setting depends on each request's context length and acceptance rate, as well as on the batch size: once the batch becomes compute-bound, speculation stops paying off. Design a runtime policy that adapts the draft length and token budget per request, or turns speculation off, using the paper's analytical speedup model as a starting point. Evaluate throughput and per-token latency on both long reasoning workloads and shorter chat workloads.
- **Build hierarchical speculation.** Sparse self-speculation reduces KV cache loading, but every drafted token still runs through the full MLP layers. Following the paper's discussion, explore a hierarchical scheme in which a cheaper drafter, such as n-gram, EAGLE-3, or multi-token prediction (MTP) heads, proposes tokens that are first verified by the PillarAttn draft model and only then by full attention. Study when each level pays off, and compare the end-to-end throughput against SparseSpec and TriForce.

## Project 10: Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management (HiSparse)

**Contact:** Jiaming Tang, Ruidong Wu

Top-K sparse attention, used in models such as DeepSeek-V3.2 and GLM-5.1 and in training-free methods such as Quest, makes long-context decoding cheap to compute: each step reads only a few thousand selected KV entries instead of the full context. However, serving systems still keep the entire KV cache in GPU memory because any token may be selected later, so each request's memory footprint still grows with its context length, and decoding hits a memory-capacity wall long before it runs out of compute. HiSparse keeps each request's full KV cache in host memory and only a small, fixed-size GPU cache managed with LRU, which turns the locality of sparse selections into an 87% hit rate with a cache only twice the Top-K size. A fused CUDA kernel resolves each layer's selections inside the decode CUDA graph without changing model outputs. HiSparse is merged into SGLang and improves peak long-context generation throughput by up to 4.7×.

- **Related paper:** <https://arxiv.org/abs/2608.07009>
- **Related codebase:** <https://github.com/sgl-project/sglang>
- **HiSparse guide:** <https://docs.sglang.io/docs/advanced_features/hisparse_guide>

**Potential Projects:**

- **Design smarter cache replacement policies.** At twice the Top-K size, LRU still misses 13.4% of the selected tokens in the paper's trace study, while the offline-optimal Bélády policy misses only 8.2%. Collect Top-K selection traces from small open models (e.g., Qwen3 with Quest or oracle Top-K attention), build a trace-driven cache simulator, and explore better policies such as frequency-aware, attention-score-aware, or learned replacement. Implement the most promising policy and measure its miss rate and per-token latency.
- **Adapt the GPU cache size to each request.** HiSparse uses the same cache size for every request and layer, fixed at deployment time, although a larger cache lowers the miss rate at the cost of GPU memory that could otherwise admit more requests. Explore dynamic policies that divide a fixed GPU memory budget across requests and layers based on their observed miss rates, and study how the best allocation depends on the host–device bandwidth (e.g., PCIe vs. NVLink-C2C). Evaluate the trade-off between batch size, miss rate, and throughput.
- **Serve long contexts on a single consumer GPU.** Upstream HiSparse targets large DSA models on multi-GPU servers, but the same idea can help memory-constrained devices. Build a lightweight HiSparse-style prototype for small dense models that keeps the full KV cache in CPU memory, uses Quest to select pages, and caches hot pages on the GPU. Compare the longest servable context, the number of concurrent requests, and the decoding throughput on a single consumer GPU (e.g., 24 GB) against keeping the full KV cache on the GPU.

## Project 11: Efficient Deployment for Autoregressive Image Generation with LPD

**Contact:** Zhuoyang Zhang

Locality-aware Parallel Decoding (LPD) accelerates autoregressive image generation by predicting multiple image tokens in parallel. Its architecture uses learnable position queries to support flexible generation orders and group sizes, while allowing queries within each group to attend to one another. Its locality-aware schedule selects positions that are close to existing context but spatially separated from other positions generated in the same step, enabling greater parallelism while maintaining image quality. On ImageNet class-conditional generation, LPD reduces decoding steps from 256 to 20 at 256×256 resolution and from 1,024 to 48 at 512×512 resolution, with at least 3.4× lower latency than the previous parallel autoregressive models evaluated in the paper. LPD also supports 1024×1024 text-to-image generation, reducing decoding steps from 4,096 to 64.

- **Related paper:** <https://arxiv.org/abs/2507.01957>
- **Related codebase:** <https://github.com/mit-han-lab/lpd>
- **Demo:** <https://www.youtube.com/watch?v=_HA3cPhdBz8>

**Potential Projects:**

- **Efficient Inference Runtimes:** Build an optimized LPD inference pipeline using `torch.compile`, CUDA Graphs, and reusable memory buffers. Since group sizes are known before generation, precompute per-step indices and guidance scales, reuse KV-cache allocations, and reduce CPU–GPU synchronization. Explore fusion opportunities in token preparation, classifier-free guidance, and sampling. Measure both token-generation latency and end-to-end image-generation latency, including the VQ decoder.
- **Low-Precision Deployment:** Explore low-bit weight quantization and mixed-precision execution for LPD on a target device. Collect calibration data across early and late decoding steps, context and query tokens, and conditional and unconditional branches. Identify layers that require higher precision to preserve generation quality, and investigate how quantization benefits change with batch size and parallel group size. Evaluate actual latency and peak memory alongside model size and generation quality.
- **Specialized Attention Kernels:** Optimize attention and KV-cache updates for LPD's block-structured visibility pattern: context tokens attend to available context, while query tokens additionally attend to other queries in the same group. Compare explicit masking with separate context/query attention operations or a specialized fused kernel. Exploit contiguous cache regions and the temporary lifetime of query KV entries to reduce indexing and memory overhead, and benchmark against the existing PyTorch SDPA implementation across decoding stages.
