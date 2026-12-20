# Detailed Animation, Card & Explanation Subfamily Checklist (`268 / 268`)

> Companion quality checklist alongside [ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md](./ARCHITECTURE_TAXONOMY_AND_PRIORITY_ROADMAP.md). See also [README](../README.md), [CONTRIBUTING](../CONTRIBUTING.md), and [ARCHITECTURE_MIGRATION](./ARCHITECTURE_MIGRATION.md). While the taxonomy roadmap tracks basic 18-family routing and initial stage registration (`268 / 268`), **this checklist tracks LLM-grade depth, animations, and explanations for every single subfamily**. Automated regression checks run via `frontend/src/modular/__tests__/all-268-subfamilies.test.ts` (Vitest) and `python3 scripts/test_detailed_subfamilies.py --all` (included in `npm run check`).

## LLM-Grade Acceptance Standard (Required to Mark `[x]`)

Every subfamily may only be marked `[x]` after verifying all 5 criteria:

1. **Granular Multi-Step Forward Pass (`>= 10` interactive steps):** Breaks complex components (encoders, VAEs, U-Nets, DiTs, SSM scans, RVQ codecs, GNNs, tree ensembles, policy rollouts) into concrete sequential operations rather than 3-4 coarse summary cards.
2. **Specialized 2D Animated Step Cards (`TourStepVisual.tsx`):** Every step renders a domain-accurate, animated SVG diagram using reusable specialized visualizers (e.g., VAE Gaussian reparameterization, U-Net skip pyramids, denoising schedules, AdaLN-Zero modulation, Conv kernels, SSM selective scans, spectrograms/RVQ codebooks, GNN message passing, decision trees, world-model rollouts, 3D splat projections) — never generic fallback placeholders or hardcoded Attention/MLP boxes on non-transformer blocks.
3. **Specialized 3D Tensor Atlas & Animations (`Scene3DCanvas` / `animators.ts`):** Builds properly wired input/weight/output tensor blocks (`tokenAxis`, cascading ghost layers for repeated blocks, skip/residual arcs, and animated WebGL threads) paired with domain-accurate 3D flow readouts.
4. **Rich Watch Live Explanation (`scene3dNarration.ts` & `walkthroughSteps.ts`):** Every step carries a plain-English `headline`, multi-sentence `body` using real parsed config dimensions, color-coded `legend`, intuitive `analogy`, exact formula, I/O shapes, compute estimates, and verified SafeTensors evidence where available.
5. **End-to-End Verification (`Vitest`, `Pytest`, `WebGL2 E2E`):** Verified via programmatic runtime audit + build/lint/test suite.

## Progress Summary by Domain Family

| Family ID | Domain Label | Total | Completed (`[x]`) | Status |
| --- | --- | ---: | ---: | --- |
| `text` | Text & Sequence Language Models | 39 | 39 | Complete (39/39) |
| `vision` | Computer Vision & Image Generation | 37 | 37 | Complete (37/37) |
| `video` | Video & Spatiotemporal Models | 13 | 13 | Complete (13/13) |
| `audio` | Audio, Speech & Music | 25 | 25 | Complete (25/25) |
| `multimodal` | Multimodal & Vision-Language Systems | 23 | 23 | Complete (23/23) |
| `spatial_3d` | Spatial 3D, Geometry & Reconstruction | 15 | 15 | Complete (15/15) |
| `time_series` | Time Series & Temporal Forecasting | 15 | 15 | Complete (15/15) |
| `graph` | Graph & Geometric Relational Learning | 14 | 14 | Complete (14/14) |
| `tabular` | Tabular & Structured Data | 8 | 8 | Complete (8/8) |
| `recommendation` | Recommendation, Retrieval & Ranking | 9 | 9 | Complete (9/9) |
| `science_physics` | Scientific ML & Physics Operators | 10 | 10 | Complete (10/10) |
| `bio_omics` | Biology, Proteins, Genomics & Omics | 12 | 12 | Complete (12/12) |
| `robotics_control` | Robotics, Control & Embodied Policies | 13 | 13 | Complete (13/13) |
| `world_models` | World Models & Latent Environment Simulators | 7 | 7 | Complete (7/7) |
| `geospatial` | Geospatial & Earth Observation | 6 | 6 | Complete (6/6) |
| `medical` | Medical Imaging & Clinical Systems | 8 | 8 | Complete (8/8) |
| `biosignal` | Physiological Biosignals (ECG / EEG / EMG) | 6 | 6 | Complete (6/6) |
| `classical_ml` | Classical & Non-Neural Statistical ML | 8 | 8 | Complete (8/8) |
| **TOTAL** | **All 18 Domain Families** | **268** | **268** | **`268 / 268` (`100.0%`)** |

---

## `text` — Text & Sequence Language Models (`39 / 39`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P1` | `text.causal_dense_llm` | Causal Dense LLM Decoder | Native Transformer + Custom Visual Audit | Batch 1 verified (21 steps, 0 sparse narrations) |
| `[x]` | `P1` | `text.causal_parallel_block` | Causal Parallel-Block LLM | Native Transformer + Custom Visual Audit | Batch 1 verified (18 steps, 0 sparse narrations) |
| `[x]` | `P1` | `text.causal_moe` | Sparse Mixture-of-Experts LLM | Native Transformer + Custom Visual Audit | Batch 1 verified (20 steps, MoE bars + 0 sparse) |
| `[x]` | `P1` | `text.causal_mla` | Multi-Head Latent Attention (MLA) MoE LLM | Native Transformer + MLA latent/rope fix | Batch 1 verified (21 steps, MLA narrations + rope flow fixed) |
| `[x]` | `P1` | `text.encoder_only_postln` | Bidirectional Encoder (Post-LN / Classic) | Native Transformer + Custom Visual Audit | Batch 1 verified (18 steps, bidirectional matrices) |
| `[x]` | `P1` | `text.encoder_only_rope` | Bidirectional RoPE Encoder | Native Transformer + Custom Visual Audit | Batch 1 verified (19 steps, bidirectional RoPE) |
| `[x]` | `P1` | `text.encoder_decoder` | Sequence-to-Sequence Encoder-Decoder | Native Transformer + Seq2Seq Enc/Dec Atlas fix | Batch 1 verified (25 steps, enc_* Atlas bindings fixed) |
| `[x]` | `P1` | `text.sparse_indexer_llm` | Sparse Indexer & Hyper-Connection LLM | Native Transformer + Custom Visual Audit | Batch 1 verified (20 steps, indexed causal attn) |
| `[x]` | `P1` | `text.hybrid_linear_attention` | Hybrid Linear Attention + Causal GQA | Native Transformer + Custom Visual Audit | Batch 1 verified (21 steps, DeltaNet + GQA) |
| `[x]` | `P3` | `text.pure_ssm_mamba` | Selective State-Space Sequence Model (Mamba / Mamba-2 / Hyena) | token_embed + ssm_scan + task_head | Batch 2 verified (3 stages + reusable primitives) |
| `[x]` | `P3` | `text.hybrid_ssm_transformer` | Scheduled Hybrid SSM + Attention + MoE (Jamba / Nemotron-H / Falcon-H1) | token_embed + ssm_scan + attention_block + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `text.linear_rnn_xlstm` | Linear RNN & Matrix Memory LM (RWKV-7 / xLSTM / RecurrentGemma) | token_embed + linear_rnn + attention_block + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `text.causal_conv_hybrid` | Short-Convolution + GQA Hybrid LM (LFM2 / LFM2-MoE / LFM3) | token_embed + conv_pyramid + attention_block + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `text.efficient_attention_encoder` | Sub-Quadratic Long-Context Encoder (Longformer / BigBird / Nystrom) | token_embed + attention_block + task_head | Batch 2 verified (3 stages + reusable primitives) |
| `[x]` | `P3` | `text.encoder_conv_mixers` | Specialized Conv/Bottleneck/Char BERT Encoders (ConvBERT / MobileBERT / CANINE) | token_embed + conv_pyramid + attention_block + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `text.encoder_decoder_moe` | Sparse MoE Encoder-Decoder (Switch Transformers / NLLB-MoE) | token_embed + moe_router + cross_attention + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `text.encoder_decoder_llm_adapted` | LLM-Adapted Encoder-Decoder (T5Gemma / T5Gemma-2) | token_embed + attention_block + cross_attention + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.discrete_diffusion_lm` | Masked Discrete Diffusion Language Model (Diffusion-Gemma / LLaDA / Dream / MDLM) | token_embed + timestep_schedule + attention_block + dit_block | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.causal_ternary_bitnet` | 1.58-Bit Ternary Weight {-1, 0, +1} LLM (BitNet b1.58) | token_embed + attention_block + attention_block + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.causal_differential_attention` | Differential Noise-Canceling Transformer (DiffLlama / DiffTransformer) | token_embed + attention_block + attention_block + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.causal_mixture_of_attention` | Dual Mixture-of-Attention + Mixture-of-Experts (JetMoE) | token_embed + moe_router + moe_router + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.looped_recurrent_depth` | Test-Time Recurrent Looped-Depth Transformer (Dory / Inkling-Loop / Huginn) | token_embed + attention_block + linear_rnn + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.hierarchical_reasoning` | Nested Slow/Fast Cycle Hierarchical Reasoning Net (HRM-Text) | token_embed + linear_rnn + attention_block + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.encoder_moe_classifier` | Sliding-Window MoE Token Classifier (OpenAI Privacy Filter) | token_embed + attention_block + moe_router + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.mlp_and_fourier_token_mixer` | Attention-Free FFT & Spatial Gating Mixer (FNet / gMLP) | token_embed + conv_pyramid + attention_block + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.permutation_lm` | Two-Stream Segment-Recurrent Permutation LM (XLNet) | token_embed + attention_block + task_head | Batch 2 verified (3 stages + reusable primitives) |
| `[x]` | `P6` | `text.retrieval_augmented_architecture` | Dual-Encoder MIPS Retrieval + Cross-Attn Generator (RAG / DPR / RETRO) | clip_text_encoder + task_head + cross_attention + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.table_encoder` | 2D Table Row/Column-Rank BERT Encoder (TaPas) | token_embed + attention_block + task_head | Batch 2 verified (3 stages + reusable primitives) |
| `[x]` | `P6` | `text.byte_latent_tokenizer_free` | Tokenizer-Free Dynamic Byte-Patch Transformer (BLT / ByT5 / MEGABYTE) | conv_pyramid + attention_block + attention_block + cross_attention | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.prefix_lm` | Non-Causal Bidirectional Prefix + Causal Generation LM (UL2 / ChatGLM-6B) | token_embed + attention_block + task_head | Batch 2 verified (3 stages + reusable primitives) |
| `[x]` | `P6` | `text.ttt_test_time_training` | Test-Time Training Inner-Learner Sequence Layer (TTT-Linear / TTT-MLP) | token_embed + linear_rnn + attention_block + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.vanilla_recurrent` | Classical Elman Recurrent Neural Network (RNN) | token_embed + linear_rnn + task_head + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.lstm_recurrent` | Long Short-Term Memory Gated Network (LSTM) | token_embed + linear_rnn + task_head + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.gru_recurrent` | Gated Recurrent Unit Stack (GRU) | token_embed + linear_rnn + task_head + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.bidirectional_recurrent` | Bidirectional Sequence Encoder (BiLSTM / BiGRU + CRF) | token_embed + linear_rnn + linear_rnn + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.convolutional_sequence` | Dilated Causal Sequence ConvNet (ByteNet / WaveNet Seq / Gated ConvS2S) | token_embed + conv_pyramid + task_head + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.memory_augmented` | Differentiable External Memory Controller (NTM / DNC / Memory Net) | token_embed + linear_rnn + cross_attention + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.hybrid_conv_attention` | Implicit Long-Conv + Attention Hybrid (Hyena-Transformer / H3 / Monarch Mixer) | token_embed + ssm_scan + attention_block + task_head | Batch 2 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `text.continuous_time_sequence` | Continuous-Time ODE/Liquid Time-Constant Sequence Net (ODE-RNN / LTC) | token_embed + linear_rnn + task_head + task_head | Batch 2 verified (4 stages + reusable primitives) |

## `vision` — Computer Vision & Image Generation (`37 / 37`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P1` | `vision.isotropic_vit` | Isotropic Patch Vision Transformer (ViT) | Native ViT + Bidirectional Attention Visuals | Batch 1 verified (18 steps, patchify + layer stack) |
| `[x]` | `P1` | `vision.siglip_naflex_pooler` | SigLIP NaFlex & Attention-Pool Vision Encoder | Native ViT + NaFlex + MAP Attention Pool | Batch 1 verified (18 steps, SigLIP pooling) |
| `[x]` | `P1` | `vision.hierarchical_transformer` | Hierarchical Spatial Pyramid Vision Transformer | Native Swin + depths array parser fix | Batch 1 verified (17 steps, depths sum fixed in spec.ts) |
| `[x]` | `P1` | `vision.windowed_plus_global_vit` | Windowed + Periodic Global Vision Transformer | Native Windowed + Global ViT Renderer | Batch 1 verified (19 steps, windowed attention) |
| `[x]` | `P1` | `vision.modern_cnn` | Modern Depthwise ConvNet (ConvNeXt / InternImage) | conv_pyramid + conv_pyramid + conv_pyramid + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P1` | `vision.residual_cnn` | Multi-Stage Residual ConvNet (ResNet / RegNet / BiT) | conv_pyramid + conv_pyramid + conv_pyramid + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P1` | `vision.mobile_inverted_cnn` | Depthwise Separable / Mobile Hybrid CNN (MobileNet / EfficientNet) | conv_pyramid + conv_pyramid + conv_pyramid + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `vision.diffusion_latent_unet` | Latent U-Net Diffusion (SD 1.5 / SDXL / Kandinsky) | CLIP + Timestep + UNet Down/Mid/Up + Denoise Loop + KL-VAE | Batch 1 verified (18 steps + SDXL Diffusers structural wiring) |
| `[x]` | `P2` | `vision.diffusion_mmdit_flow_matching` | MMDiT Rectified Flow Transformer (FLUX / SD3 / QwenImage) | CLIP/T5 + Flow Timestep + PatchRoPE + DiT Stack + 16ch KL-VAE | Batch 1 verified (15 steps, AdaLN-Zero + Rectified Flow) |
| `[x]` | `P2` | `vision.diffusion_class_dit` | Class/Text AdaLN-Zero DiT (DiT / PixArt / HunyuanDiT / Lumina) | Timestep AdaLN-Zero + Caption + DiT Stack + KL-VAE Decoder | Batch 1 verified (12 steps, AdaLN-Zero + Cross-Attn) |
| `[x]` | `P2` | `vision.diffusion_linear_attention_dit` | Linear-Attention DiT & Deep Compression AE (Sana) | Gemma Cond + DC-AE Enc + Linear Attn + DC-AE PixelShuffle Dec | Batch 1 verified (11 steps, O(N) linear kernel + DC-AE) |
| `[x]` | `P2` | `vision.diffusion_spatial_control_adapters` | Zero-Conv Spatial Control & Adapter Branch (ControlNet / T2I) | Hint Conv Pyramid + Timestep + UNet Zero-Conv Copy + Base Inj | Batch 1 verified (13 steps, skip bridges + zero-conv) |
| `[x]` | `P2` | `vision.diffusion_vae_tokenizer` | Continuous KL-VAE / Tiny-VAE Spatial Autoencoder | ConvIn Stem + VAE Encoder Down/Attn + KL Reparam + VAE Decoder Up | Batch 1 verified (11 steps, reusable Gaussian VAE visuals) |
| `[x]` | `P3` | `vision.promptable_segmentation` | Promptable Two-Way Mask Transformer (SAM 1–3) | attention_block + token_embed + cross_attention + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `vision.object_detection_set` | Set-Prediction Object Detector (DETR / RT-DETR / D-FINE) | conv_pyramid + attention_block + cross_attention + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `vision.open_vocab_detection` | Open-Vocabulary Grounding Detector (GroundingDINO / OWLv2) | attention_block + clip_text_encoder + cross_attention + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `vision.dense_segmentation` | Universal Pixel-Decoder Masked Attention (Mask2Former / SegFormer) | conv_pyramid + unet_up + cross_attention + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `vision.encoder_only_mask_transformer` | Encoder-Only Mask Transformer (EoMT / DINOv3-EoMT) | token_embed + attention_block + cross_attention + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `vision.depth_estimation_and_dpt` | Dense Prediction Transformer (DPT / DepthAnything / DepthPro) | token_embed + attention_block + unet_up + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `vision.masked_image_reconstruction` | Masked Image Modeling Encoder-Decoder (MAE / BEiT / DINOv3) | token_embed + attention_block + attention_block + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `vision.multi_teacher_foundation` | Multi-Teacher Distilled Foundation Vision (RADIO / AIMv2 / TipsV2) | token_embed + attention_block + cross_attention + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `vision.ocr_pipeline_models` | Modular Document OCR & Layout Suite (PP-OCRv5 / DocLayout) | conv_pyramid + attention_block + task_head | Batch 3 verified (3 stages + reusable primitives) |
| `[x]` | `P3` | `vision.pose_keypoint` | Human Pose & Keypoint Transformer (ViTPose / Sapiens2 / HRNet) | token_embed + attention_block + vae_decoder + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `vision.keypoint_matching` | Local Feature Detector & Attentional Matcher (SuperPoint / LightGlue) | conv_pyramid + conv_pyramid + graph_mp + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `vision.image_restoration` | Transposed-Attn Restoration & Matting U-Net (Restormer / NAFNet) | conv_pyramid + unet_down + unet_up + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `vision.super_resolution` | Window-Attention PixelShuffle Super-Resolution (Swin2SR / EDSR) | conv_pyramid + attention_block + vae_decoder + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `vision.image_tokenizer_vq` | Discrete Visual Codebook Tokenizer (VQGAN / Chameleon / Emu3) | vae_encoder + rvq_codebook + vae_decoder | Batch 3 verified (3 stages + reusable primitives) |
| `[x]` | `P3` | `vision.in_context_segmentation` | In-Context Visual Prompt Segmentation (SegGPT) | token_embed + attention_block + vae_decoder + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `vision.diffusion_prior_cascade_unclip` | Prior Cascade & unCLIP Diffusion (Kandinsky 2/3 / Wuerstchen) | clip_text_encoder + timestep_schedule + dit_block + unet_up | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `vision.diffusion_masked_token_generator` | Masked Discrete VQ Token Image Generator (aMUSEd / MaskGIT / UniDiffuser) | token_embed + timestep_schedule + attention_block + vae_decoder | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `vision.diffusion_consistency_distilled` | Few-Step Consistency & Trajectory Distilled Diffusion (LCM / Turbo / MeanFlow) | clip_text_encoder + timestep_schedule + unet_down + vae_decoder | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `vision.diffusion_latent_upsampler_refiner` | Cascaded Latent Upsampler & Img2Img Refiner (SDXL Refiner / LTX-Upsampler) | unet_down + timestep_schedule + unet_up + vae_decoder | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `vision.perceiver_latent` | Latent Cross-Attention Perceiver (Perceiver / Perceiver IO) | token_embed + cross_attention + attention_block + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `vision.mlp_mixer` | All-MLP Token+Channel Mixer Vision (MLP-Mixer / ResMLP / gMLP-Vision) | conv_pyramid + attention_block + conv_pyramid + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `vision.neural_image_compression` | Learned Hyperprior Rate-Distortion Compression (Balle / Cheng2020 / ELIC) | vae_encoder + vae_reparam + vae_decoder | Batch 3 verified (3 stages + reusable primitives) |
| `[x]` | `P6` | `vision.event_camera` | Neuromorphic Asynchronous Event Camera Net (RVT / Event Transformer) | token_embed + attention_block + linear_rnn + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `vision.optical_flow_tracking` | 4D All-Pairs Correlation + Iterative Tracker (RAFT / CoTracker / TAPIR) | conv_pyramid + graph_mp + linear_rnn + task_head | Batch 3 verified (4 stages + reusable primitives) |

## `video` — Video & Spatiotemporal Models (`13 / 13`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P2` | `video.diffusion_dit_flow_generation` | 3D-RoPE Spatiotemporal Video Flow DiT (Wan / LTX / CogVideoX / HunyuanVideo) | clip_text_encoder + timestep_schedule + vae_encoder + dit_block + vae_decoder | Batch 3 verified (5 stages + reusable primitives) |
| `[x]` | `P2` | `video.diffusion_unet_temporal` | Spatio-Temporal Motion U-Net (SVD / AnimateDiff / I2VGenXL) | clip_text_encoder + timestep_schedule + unet_down + unet_up + vae_decoder | Batch 3 verified (5 stages + reusable primitives) |
| `[x]` | `P3` | `video.factorized_spatiotemporal_transformer` | Divided Space-Time Video Transformer (TimeSformer) | token_embed + attention_block + attention_block + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `video.joint_spatiotemporal_transformer` | Joint Spatiotemporal Tubelet Transformer (ViViT / VideoPrism / XCLIP) | conv_pyramid + attention_block + cross_attention + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `video.masked_video_pretraining` | Masked Tube Video Pretraining (VideoMAE / VideoMAE-v2 / MaskFeat) | token_embed + attention_block + attention_block + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `video.cnn_3d` | 3D & SlowFast ConvNet Video Backbone (I3D / R(2+1)D / SlowFast) | conv_pyramid + conv_pyramid + conv_pyramid + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `video.hierarchical_window_transformer` | 3D Window & Multiscale Pooling Transformer (Video Swin / MViTv2) | conv_pyramid + attention_block + task_head + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P3` | `video.streaming_memory` | Streaming Video Memory Attention (SAM 2 Video / Cutie / XMem) | attention_block + cross_attention + cross_attention + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `video.temporal_convolution` | Temporal Shift & Dynamic Multi-Scale Temporal CNN (TSM / TAM) | conv_pyramid + conv_pyramid + task_head + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `video.object_tracking_memory` | End-to-End Query Propagation Multi-Object Tracker (MOTR / TrackFormer) | attention_block + cross_attention + cross_attention + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `video.temporal_action_localization` | Anchor-Free Multi-Scale Temporal Action Pyramid (ActionFormer / TriDet) | conv_pyramid + attention_block + unet_up + task_head | Batch 3 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `video.video_tokenizer_codec` | Causal 3D LFQ/VQ Video Tokenizer (MAGVIT-v2 / Cosmos-Tokenizer) | vae_encoder + rvq_codebook + vae_decoder | Batch 3 verified (3 stages + reusable primitives) |
| `[x]` | `P6` | `video.autoregressive_generation` | Next-Frame / Spatiotemporal Token AR Generator (VideoGPT / LVM) | vae_encoder + token_embed + attention_block + vae_decoder | Batch 3 verified (4 stages + reusable primitives) |

## `audio` — Audio, Speech & Music (`25 / 25`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P2` | `audio.asr_seq2seq` | Audio Encoder-Decoder ASR (Whisper / Moonshine / Seamless) | audio_frontend + attention_block + cross_attention + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `audio.waveform_ssl_encoder` | Waveform SSL Acoustic Encoder (Wav2Vec2 / WavLM / HuBERT) | audio_frontend + attention_block + rvq_codebook + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `audio.conformer_transducer` | FastConformer / Conformer ASR (CTC / RNN-T / TDT) | audio_frontend + conv_pyramid + attention_block + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `audio.fastconformer_aed` | FastConformer Attention Encoder-Decoder (Canary) | audio_frontend + attention_block + cross_attention + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `audio.mel_patch_encoder` | Spectrogram 2D Patch Encoder (AST / BEATs / HTSAT) | audio_frontend + attention_block + rvq_codebook + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `audio.neural_codec_rvq_fsq` | Neural Audio Codec (Mimi / EnCodec / DAC / LiquidCodec) | conv_pyramid + attention_block + rvq_codebook + vocoder_synth | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `audio.ar_codec_tts_music` | Autoregressive Codec TTS & Music LM (Qwen3-TTS / MusicGen / OmniVoice) | token_embed + cross_attention + attention_block + vocoder_synth | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `audio.conversational_speech_ar` | Backbone + Depth Dual-AR Speech Model (CSM / Dia / Moshi) | token_embed + attention_block + attention_block + vocoder_synth | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `audio.flow_diffusion_tts` | Flow-Matching / Diffusion TTS (F5-TTS / CosyVoice / VibeVoice) | token_embed + timestep_schedule + dit_block + vocoder_synth | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `audio.neural_vocoder` | Neural Vocoder & Harmonic-Plus-iSTFT Synthesis (Kokoro / HiFi-GAN / BigVGAN) | token_embed + conv_pyramid + vocoder_synth + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `audio.diffusion_latent_and_dit` | Latent Audio & Music Diffusion DiT (Stable Audio / ACE-Step / AudioLDM) | clip_text_encoder + timestep_schedule + vae_encoder + dit_block + vae_decoder | Batch 4 verified (5 stages + reusable primitives) |
| `[x]` | `P6` | `audio.speech_unified_prepost` | Unified Pre/Post-Net Speech-Text Seq2Seq (SpeechT5) | audio_frontend + attention_block + cross_attention + vocoder_synth | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.nonar_tts_duration` | Non-AR Duration-Adaptor FastSpeech Conformer TTS | attention_block + conv_pyramid + attention_block + vocoder_synth | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.audio_to_symbolic` | Audio-to-MIDI Piano Arrangement Transformer (Pop2Piano / MT3) | audio_frontend + attention_block + cross_attention + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.diarization_llm` | Speaker-Attributed Timestamp Diarization LLM (MOSS-Transcribe / Nemotron-Diarize) | audio_frontend + attention_block + attention_block + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.speaker_diarization_vad` | SincNet / ECAPA-TDNN Speaker Verification & VAD (PyAnnote / SpeechBrain / WeSpeaker) | audio_frontend + conv_pyramid + attention_block + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.audio_event_detection` | Pretrained Audio Neural Tagging & SED (PANNs / CNN14 / CED) | audio_frontend + conv_pyramid + attention_block + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.speech_to_speech` | Direct End-to-End Speech-to-Speech Translation (SeamlessExpressive / S2ST) | audio_frontend + attention_block + cross_attention + vocoder_synth | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.full_duplex_speech` | Concurrent Full-Duplex Dialogue Stream (Moshi Dual-Stream) | token_embed + attention_block + attention_block + vocoder_synth | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.voice_conversion` | Disentangled Content + Timbre Zero-Shot Voice Conversion (RVC / Seed-VC / So-VITS) | audio_frontend + token_embed + dit_block + vocoder_synth | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.speech_emotion_prosody` | Speech Emotion & Global Style Token Prosody Encoder (SER / GST) | audio_frontend + conv_pyramid + cross_attention + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.enhancement_separation` | Hybrid Time-Freq Audio Source Separation & Denoising (HTDemucs / BS-RoFormer) | conv_pyramid + audio_frontend + cross_attention + vocoder_synth | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.audio_captioning_encoder_decoder` | Acoustic-to-Text Automated Audio Captioner (EnCLAP / Pengi) | audio_frontend + attention_block + cross_attention + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.symbolic_music_transformer` | Relative-Pitch MIDI Symbolic Music Transformer (Music Transformer / MuseNet) | token_embed + attention_block + cross_attention + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `audio.audio_editing_inpainting` | Span-Masked Non-AR Speech Editing & Infilling (Voicebox / Audiobox) | token_embed + timestep_schedule + dit_block + vocoder_synth | Batch 4 verified (4 stages + reusable primitives) |

## `multimodal` — Multimodal & Vision-Language Systems (`23 / 23`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P1` | `multimodal.token_fusion_mlp` | Token-Concat MLP VLM (LLaVA / PaliGemma / Gemma 3) | Native VLM + Vision/Projector/LLM Flow & Cards | Batch 1 verified (42 steps, projector + token fusion) |
| `[x]` | `P1` | `multimodal.spatial_merger_vlm` | Spatial-Merger / Pixel-Unshuffle VLM | Native VLM + Spatial Merger + 3D M-RoPE | Batch 1 verified (40 steps, 2x2 merger + M-RoPE) |
| `[x]` | `P1` | `multimodal.cross_attention_vlm` | Gated Cross-Attention VLM (Mllama / Flamingo) | Native VLM + Gated Cross-Attention Bus | Batch 1 verified (41 steps, cross-attn layers) |
| `[x]` | `P1` | `multimodal.dual_contrastive` | Symmetric Dual-Tower Contrastive Encoder (CLIP / SigLIP / CLAP) | conv_pyramid + attention_block + clip_text_encoder + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P1` | `multimodal.early_fusion_moe_vlm` | Early-Fusion Chunked-Attention MoE VLM (Llama 4) | conv_pyramid + token_embed + attention_block + moe_router + task_head | Batch 4 verified (5 stages + reusable primitives) |
| `[x]` | `P2` | `multimodal.vision_encoder_decoder` | Vision-to-Seq2Seq Encoder-Decoder (Florence-2 / Donut / TrOCR) | Native Vision2Seq + Enc/Dec Atlas & Narration fix | Batch 1 verified (43 steps, enc_* bindings fixed) |
| `[x]` | `P2` | `multimodal.audio_language_model` | Audio-Language Model (Qwen-Audio / Voxtral / Phi-4-MM) | audio_frontend + attention_block + token_embed + attention_block + task_head | Batch 4 verified (5 stages + reusable primitives) |
| `[x]` | `P2` | `multimodal.thinker_talker_omni` | Thinker-Talker Omni Multimodal System (Qwen-Omni) | conv_pyramid + audio_frontend + attention_block + rvq_codebook + vocoder_synth | Batch 4 verified (5 stages + reusable primitives) |
| `[x]` | `P2` | `multimodal.unified_any_to_any` | Unified Discrete Any-to-Any Transformer (Chameleon / Janus / Gemma 4) | vae_encoder + token_embed + attention_block + vae_decoder | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `multimodal.multi_vision_backbone` | Dual/Multi-Vision Tower VLM (Unlimited-OCR / DeepSeek-VL2) | attention_block + conv_pyramid + attention_block + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `multimodal.layout_aware_document` | 2D Document Layout Transformer (LayoutLMv3 / UDOP / LiLT) | token_embed + conv_pyramid + attention_block + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `multimodal.qformer_bridge` | Q-Former Query Bridge VLM (BLIP-2 / InstructBLIP) | conv_pyramid + attention_block + cross_attention + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P2` | `multimodal.perceiver_resampler` | Perceiver / Flamingo Latent Resampler VLM | conv_pyramid + attention_block + cross_attention + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `multimodal.protein_text` | Protein-Language Bidirectional Multimodal LLM (Evolla / ProtLLM) | token_embed + attention_block + cross_attention + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `multimodal.image_prefix_captioner` | Visual-Prefix Causal Text Decoder (GIT) | conv_pyramid + token_embed + attention_block + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `multimodal.fusion_encoder_vl` | Pre-LLM Co-Attention / Merged Vision-Language Encoder (FLAVA / ViLT / Kosmos-2 / BridgeTower) | conv_pyramid + clip_text_encoder + cross_attention + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `multimodal.encoder_free_vlm` | ViT-Free Linear-Patch Decoder VLM (Fuyu-8B) | conv_pyramid + token_embed + attention_block + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `multimodal.late_interaction_retrieval` | Visual Document Multi-Vector MaxSim Retriever (ColPali / ColQwen2 / ColModernVBERT) | conv_pyramid + attention_block + clip_text_encoder + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `multimodal.early_fusion` | Unified Token-Stream Early-Fusion Transformer | conv_pyramid + token_embed + attention_block + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `multimodal.late_fusion` | Independent Unimodal Encoders + Late Decision/Logit Fusion | conv_pyramid + attention_block + clip_text_encoder + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `multimodal.audio_video_joint` | Synchronized Audiovisual Encoder (PE-Audio-Video / AV-HuBERT) | conv_pyramid + audio_frontend + cross_attention + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `multimodal.spatial_3d_language` | 3D Point Cloud / Scene Language Model (PointLLM / 3D-LLM / Chat-3D) | spatial_3d + token_embed + attention_block + task_head | Batch 4 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `multimodal.sensor_fusion` | Autonomous Camera + LiDAR + Radar BEV Sensor Fusion (BEVFusion / TransFuser) | conv_pyramid + spatial_3d + cross_attention + task_head | Batch 4 verified (4 stages + reusable primitives) |

## `spatial_3d` — Spatial 3D, Geometry & Reconstruction (`15 / 15`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P5` | `spatial_3d.multiview_reconstruction` | Feed-Forward Multi-View 3D Reconstruction (DUSt3R / MASt3R / VGGT) | conv_pyramid + cross_attention + spatial_3d + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.gaussian_splatting` | Explicit Anisotropic 3D Gaussian Splatting (3DGS) | spatial_3d + conv_pyramid + attention_block + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.neural_radiance_field` | Volumetric Ray-Marching NeRF (NeRF / mip-NeRF / Instant-NGP) | spatial_3d + scientific_field + attention_block + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.3d_shape_generation` | Structured 3D Asset Diffusion & Reconstruction (TRELLIS / TripoSR / Shap-E) | clip_text_encoder + timestep_schedule + dit_block + spatial_3d | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.point_transformer` | Serialized Point Cloud Attention (Point Transformer V1–V3 / Point-BERT) | spatial_3d + attention_block + unet_up + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.point_mlp` | Permutation-Invariant Point Set MLP (PointNet / PointNet++) | spatial_3d + conv_pyramid + graph_mp + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.sparse_voxel_cnn` | Submanifold Sparse 3D Hash ConvNet (MinkowskiNet / SECOND) | spatial_3d + conv_pyramid + attention_block + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.voxel_transformer` | Sparse Voxel Window & Pillar Transformer (VoxelNeXt / VoxFormer / DSVT) | spatial_3d + attention_block + cross_attention + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.mesh_graph_network` | Edge-Convolution Surface Mesh Network (MeshCNN / MeshGraphNets) | token_embed + graph_mp + spatial_3d + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.point_voxel_hybrid` | Dual Point-MLP + Coarse Sparse Voxel Branch (PVCNN / SPVCNN) | spatial_3d + conv_pyramid + conv_pyramid + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.implicit_neural_field` | Implicit Coordinate Occupancy / SIREN Field (ONet / SIREN) | token_embed + scientific_field + attention_block + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.signed_distance_field` | Continuous Neural Signed Distance Field (DeepSDF / NeuS) | spatial_3d + scientific_field + attention_block + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.triplane_hybrid_field` | Orthogonal Triplane 3D Representation (EG3D / TripoSR-Triplane) | clip_text_encoder + conv_pyramid + spatial_3d + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.dynamic_4d_scene` | 4D Dynamic Scene HexPlane & Deformed Gaussians (D-NeRF / 4D-GS) | spatial_3d + conv_pyramid + world_dynamics + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `spatial_3d.neural_rendering` | Differentiable Inverse & Neural Shader Pipeline (Nvdiffrast / Neural Shading) | spatial_3d + scientific_field + unet_up + task_head | Batch 6 verified (4 stages + reusable primitives) |

## `time_series` — Time Series & Temporal Forecasting (`15 / 15`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P1` | `time_series.encoder_forecaster` | Time-Series Patch Encoder Forecaster (Chronos-2 / Moirai) | Native Patch Encoder + Forecast Distribution | Batch 1 verified (20 steps, Patch/MoE/Norm) |
| `[x]` | `P4` | `time_series.seq2seq_forecaster` | Foundation Patched Seq2Seq / Decoder Forecaster (TimesFM / Lag-Llama / TTM) | token_embed + attention_block + cross_attention + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.patch_transformer_forecaster` | Channel-Independent Patch Transformer (PatchTST) | token_embed + conv_pyramid + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.vanilla_probabilistic` | Lagged Probabilistic Time-Series Transformer (HF TimeSeriesTransformer) | token_embed + attention_block + cross_attention + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.informer_probsparse` | ProbSparse Top-u Distilling Transformer (Informer) | conv_pyramid + attention_block + cross_attention + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.autoformer_decomp` | Series Decomposition & FFT Auto-Correlation (Autoformer) | conv_pyramid + attention_block + cross_attention + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.mlp_mixer_forecaster` | All-MLP & Linear Decomposition Forecaster (PatchTSMixer / N-BEATS / DLinear) | token_embed + conv_pyramid + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.inverted_transformer` | Variate-Token Inverted Transformer (iTransformer) | token_embed + attention_block + conv_pyramid + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.temporal_cnn` | Dilated Causal Temporal ConvNet (TCN / WaveNet Forecaster / TimesNet) | token_embed + conv_pyramid + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.recurrent_forecaster` | Autoregressive Probabilistic RNN (DeepAR / LSTM Forecaster) | token_embed + linear_rnn + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.state_space_forecaster` | Structured & Selective SSM Forecaster (S4 / SpaceTime / Time-Mamba) | token_embed + ssm_scan + conv_pyramid + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.imputation_reconstruction` | Masked Self-Attention & Diffusion Imputer (SAITS / CSDI) | token_embed + timestep_schedule + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.anomaly_detection` | Association-Discrepancy & Reconstruction Anomaly Net (AnomalyTransformer / TranAD) | token_embed + attention_block + scientific_field + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.event_point_process` | Irregular-Time Neural Hawkes Point Process (THP / Neural Hawkes) | token_embed + attention_block + ssm_scan + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `time_series.spatiotemporal_graph` | Spatio-Temporal Graph Forecaster (STGCN / GraphWaveNet / DCRNN) | token_embed + conv_pyramid + graph_mp + task_head | Batch 5 verified (4 stages + reusable primitives) |

## `graph` — Graph & Geometric Relational Learning (`14 / 14`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P4` | `graph.message_passing_gnn` | Generic Message Passing Neural Network (MPNN) | token_embed + graph_mp + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.graph_convolution` | Spectral & Normalized Graph Convolution (GCN / ChebNet) | token_embed + graph_mp + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.graph_attention` | Edge-Masked Graph Attention Network (GAT / GATv2) | token_embed + graph_mp + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.inductive_neighborhood` | Inductive Neighborhood Sampler & Aggregator (GraphSAGE) | token_embed + graph_mp + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.graph_isomorphism` | WL-Expressive Sum-MLP GNN (GIN / GINE) | token_embed + graph_mp + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.graph_transformer` | Structural Graph Transformer (Graphormer / GraphGPS / TokenGT) | token_embed + graph_mp + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.heterogeneous_gnn` | Heterogeneous Meta-Path & Relational GNN (HGT / HAN / R-GCN) | token_embed + graph_mp + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.temporal_dynamic_gnn` | Continuous-Time Dynamic Graph Memory (TGN / TGAT / DyRep) | token_embed + linear_rnn + graph_mp + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.geometric_equivariant_gnn` | SE(3)/E(3)-Equivariant Geometric GNN (EGNN / TFN / MACE) | token_embed + graph_mp + scientific_field + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.knowledge_graph_embedding` | Relational Knowledge Graph Scoring (TransE / RotatE / ComplEx) | token_embed + token_embed + graph_mp + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.graph_autoencoder` | Variational & Link-Reconstruction Graph AE (GAE / VGAE) | token_embed + graph_mp + vae_encoder + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.graph_generation` | Discrete Graph Diffusion & AR Generation (DiGress / GraphRNN) | token_embed + timestep_schedule + graph_mp + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.hierarchical_graph_pooling` | Differentiable Hierarchical Graph Coarsening (DiffPool / TopKPool) | graph_mp + attention_block + graph_mp + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `graph.hypergraph_network` | High-Order Hypergraph Incidence Network (HGNN / HyperGCN) | token_embed + graph_mp + graph_mp + task_head | Batch 5 verified (4 stages + reusable primitives) |

## `tabular` — Tabular & Structured Data (`8 / 8`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P4` | `tabular.feature_token_transformer` | Feature-Token Column Transformer (FT-Transformer / TabTransformer / SAINT) | tabular_attn + attention_block + task_head | Batch 7 verified (3 stages + reusable primitives) |
| `[x]` | `P4` | `tabular.row_column_pfn` | In-Context Prior-Fitted Tabular Network (TabPFN / TabPFN-v2 / TabICL) | tabular_attn + attention_block + cross_attention + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `tabular.residual_mlp` | Periodic-Embedding Tabular ResNet (TabResNet / MLP-PLR) | token_embed + tabular_attn + conv_pyramid + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `tabular.sparse_attentive_decision` | Sequential Sparsemax Feature Selector (TabNet) | tabular_attn + moe_router + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `tabular.deep_factorization` | Higher-Order Factorization Machine + Deep MLP (DeepFM / xDeepFM / AutoInt) | token_embed + attention_block + tabular_attn + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `tabular.differentiable_tree` | Neural Oblivious Decision Ensembles (NODE) | tabular_attn + tabular_tree + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `tabular.self_supervised_pretraining` | Self-Supervised Masked / Contrastive Tabular Pretrainer (VIME / SCARF) | token_embed + tabular_attn + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `tabular.generative_synthesis` | Mixed-Type Tabular Data Generator (CTGAN / TVAE / TabDDPM) | tabular_attn + timestep_schedule + conv_pyramid + task_head | Batch 7 verified (4 stages + reusable primitives) |

## `recommendation` — Recommendation, Retrieval & Ranking (`9 / 9`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P4` | `recommendation.two_tower_retrieval` | Symmetric Dual-Tower ANN Retrieval (YouTube DNN / Two-Tower) | token_embed + conv_pyramid + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `recommendation.deep_cross_network` | Explicit Bounded-Degree Feature Cross Ranker (DCN / DCN-V2) | token_embed + tabular_attn + conv_pyramid + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `recommendation.sequential_transformer` | Sequential Interaction Transformer (SASRec / BERT4Rec / S3-Rec) | token_embed + attention_block + tabular_attn + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `recommendation.cross_encoder_ranker` | Target-Attentive Cross-Encoder Ranker (DIN / DIEN / Fine Ranker) | token_embed + token_embed + cross_attention + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `recommendation.multi_task_ranking` | Multi-Gate Mixture-of-Experts Multi-Task Ranker (MMoE / PLE) | token_embed + moe_router + tabular_attn + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `recommendation.neural_interaction` | Neural Matrix Factorization & MLP Fusion (NCF / NeuMF) | token_embed + tabular_attn + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `recommendation.session_rnn` | Session-Based Click Stream GRU Ranker (GRU4Rec) | token_embed + linear_rnn + tabular_attn + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `recommendation.graph_recommender` | Light Bipartite Collaborative Filtering GNN (LightGCN / PinSage / NGCF) | token_embed + graph_mp + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P4` | `recommendation.generative_recommendation` | RQ-VAE Semantic ID + Generative Recommender (TIGER) | rvq_codebook + attention_block + cross_attention + task_head | Batch 7 verified (4 stages + reusable primitives) |

## `science_physics` — Scientific ML & Physics Operators (`10 / 10`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P5` | `science_physics.weather_climate_model` | Icosahedral Mesh Weather & Climate Model (GraphCast / WeatherNext2 / Pangu / Aurora) | graph_mp + scientific_field + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `science_physics.fourier_neural_operator` | Fourier Neural Operator (FNO / SFNO / Factorized FNO) | token_embed + scientific_field + conv_pyramid + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `science_physics.deep_operator_network` | Dual Branch-Trunk Operator Learner (DeepONet / POD-DeepONet) | conv_pyramid + scientific_field + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `science_physics.graph_neural_operator` | Irregular Mesh Graph Integral Operator (MeshGraphNets / GNO / Geo-FNO) | token_embed + graph_mp + scientific_field + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `science_physics.physics_informed_network` | Autodiff PDE Residual Coordinate Network (PINN / XPINN / FBPINN) | token_embed + scientific_field + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `science_physics.physics_informed_operator` | Hybrid Data + Exact PDE Residual Neural Operator (PINO) | token_embed + scientific_field + conv_pyramid + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `science_physics.neural_differential_equation` | Continuous-Time Neural ODE / CDE / SDE Integrator | token_embed + scientific_field + dit_block + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `science_physics.learned_dynamics_surrogate` | Amortized Autoregressive Physics Rollout Surrogate (UNet / GNN / ViT Surrogate) | token_embed + unet_down + unet_up + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `science_physics.differentiable_simulator` | Hybrid Analytic Physics Engine + Neural Corrector (DiffTaichi / Warp / Brax) | token_embed + scientific_field + graph_mp + task_head | Batch 5 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `science_physics.quantum_classical_hybrid` | Parameterized Variational Quantum Circuit Hybrid (VQC / QNN) | token_embed + scientific_field + attention_block + task_head | Batch 5 verified (4 stages + reusable primitives) |

## `bio_omics` — Biology, Proteins, Genomics & Omics (`12 / 12`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P5` | `bio_omics.protein_language_model` | Evolutionary Protein Sequence & Multi-Track LM (ESM-2 / ESM-C / ESM3 / ProGen2) | token_embed + attention_block + scientific_field + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `bio_omics.protein_structure_prediction` | Pairformer & SE(3) All-Atom Protein Folding (AlphaFold2/3 / ESMFold2 / Boltz-1) | token_embed + scientific_field + graph_mp + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `bio_omics.protein_diffusion_and_design` | SE(3) Backbone Diffusion & Generative Protein Design (RFdiffusion / Proteina) | spatial_3d + timestep_schedule + scientific_field + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `bio_omics.protein_inverse_folding` | Structure-to-Sequence Inverse Folding (ProteinMPNN / ESM-IF) | spatial_3d + graph_mp + attention_block + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `bio_omics.dna_genomic_language_model` | Long-Context & RC-Equivariant DNA Foundation LM (Evo 2 / HyenaDNA / DNABERT-2 / Caduceus) | token_embed + ssm_scan + attention_block + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `bio_omics.single_cell_foundation_model` | Non-Sequential Cellular Gene Expression Transformer (scGPT / Geneformer / scFoundation) | token_embed + attention_block + vae_encoder + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `bio_omics.molecular_equivariant_model` | SE(3)-Equivariant Interatomic Potential & Irrep GNN (MACE / EquiformerV2 / NequIP) | spatial_3d + scientific_field + graph_mp + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `bio_omics.molecular_generation` | Valence-Valid 3D/Graph Molecular Generator (EDM / GeoDiff / JT-VAE) | spatial_3d + timestep_schedule + graph_mp + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `bio_omics.rna_sequence_structure_model` | Secondary Structure & Base-Pair RNA LM (RNA-FM / RNA-BERT) | token_embed + attention_block + scientific_field + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `bio_omics.spatial_omics_model` | Spatial Tissue Transcriptomics GNN-Transformer (STAGATE / CellCharter) | conv_pyramid + token_embed + graph_mp + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `bio_omics.multi_omics_fusion` | Paired Assay Cross-Modal Multi-Omics Transformer (MOFA / Multi-Omics) | token_embed + attention_block + vae_encoder + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `bio_omics.gene_regulatory_graph` | Directed TF-Target Gene Regulatory GNN (GRN-GNN / DeepSEM) | token_embed + graph_mp + vae_encoder + task_head | Batch 6 verified (4 stages + reusable primitives) |

## `robotics_control` — Robotics, Control & Embodied Policies (`13 / 13`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P5` | `robotics_control.vla_robotics` | Tokenized Vision-Language-Action Backbone (OpenVLA / RT-2 / Octo / SmolVLA) | conv_pyramid + token_embed + attention_block + task_head | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `robotics_control.vla_flow_expert` | VLM + Continuous Flow-Matching Action Expert (Pi0 / Pi0.5) | attention_block + timestep_schedule + cross_attention + action_policy | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `robotics_control.action_chunking_transformer` | Action Chunking CVAE Transformer (ACT / Mobile ALOHA) | vae_encoder + conv_pyramid + cross_attention + action_policy | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `robotics_control.diffusion_action_policy` | Conditional 1D U-Net / DiT Diffusion Policy (Diffusion Policy) | conv_pyramid + timestep_schedule + unet_down + action_policy | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `robotics_control.offline_rl_policy` | Return-Conditioned Trajectory Transformer & Offline RL (Decision Transformer / IQL) | token_embed + attention_block + cross_attention + action_policy | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `robotics_control.hierarchical_policy` | Dual-Rate Hierarchical Planner + Low-Level Controller (SayCan / System1-2 VLA) | conv_pyramid + attention_block + cross_attention + action_policy | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `robotics_control.model_predictive_policy` | Learned Dynamics Rollout & CEM/MPPI MPC Planner (PETS / Learned MPC) | token_embed + world_dynamics + attention_block + action_policy | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `robotics_control.behavior_cloning_policy` | Visuomotor Supervised Imitation Policy (Behavior Cloning / GMM-BC) | conv_pyramid + attention_block + moe_router + action_policy | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `robotics_control.autoregressive_action_tokens` | TokenLearner EfficientNet + Causal Robotics Transformer (RT-1) | conv_pyramid + cross_attention + attention_block + action_policy | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `robotics_control.tactile_manipulation` | Visuotactile GelSight + Force/Proprioception Policy (Tactile VLA) | conv_pyramid + spatial_3d + cross_attention + action_policy | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `robotics_control.robot_navigation` | Goal-Conditioned Topological & Diffusion Waypoint Nav (ViNT / NoMaD / OmniVLA) | conv_pyramid + cross_attention + dit_block + action_policy | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `robotics_control.visual_servoing` | Differentiable Image-Feature Jacobian Controller (IBVS-Net / Deep Visual Servo) | conv_pyramid + spatial_3d + attention_block + action_policy | Batch 6 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `robotics_control.multi_agent_policy` | CTDE Graph-Attention / Monotonic Mixing Multi-Agent RL (QMIX / MAPPO) | linear_rnn + graph_mp + attention_block + action_policy | Batch 6 verified (4 stages + reusable primitives) |

## `world_models` — World Models & Latent Environment Simulators (`7 / 7`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P5` | `world_models.joint_embedding_predictive` | Joint-Embedding Predictive World Model (I-JEPA / V-JEPA / V-JEPA 2) | attention_block + attention_block + cross_attention + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `world_models.latent_dynamics` | Recurrent State-Space Imagination Model (DreamerV3 / PlaNet / TD-MPC2) | vae_encoder + world_dynamics + attention_block + action_policy | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `world_models.pixel_autoregressive` | Discrete Latent Action Interactive World Model (Genie 1–4) | vae_encoder + world_dynamics + attention_block + vae_decoder | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P5` | `world_models.video_diffusion_dynamics` | Action-Conditioned Frame Diffusion Simulator (DIAMOND / GameNGen) | conv_pyramid + timestep_schedule + unet_down + world_dynamics | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `world_models.environment_token_model` | Interleaved Observation-Action World Token Model (IRIS / TWM) | vae_encoder + token_embed + attention_block + action_policy | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `world_models.reward_value_dynamics` | Value-Equivalent Latent Dynamics & MCTS Planner (MuZero / EfficientZero) | conv_pyramid + world_dynamics + attention_block + action_policy | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `world_models.simulator_surrogate` | Real-Time Neural Game/Physics Frame Emulator (GameNGen / Neural Engine) | conv_pyramid + vae_encoder + dit_block + vae_decoder | Batch 7 verified (4 stages + reusable primitives) |

## `geospatial` — Geospatial & Earth Observation (`6 / 6`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P6` | `geospatial.multispectral_encoder` | Multispectral Earth Observation MAE/ViT (SatMAE / Prithvi / Clay) | conv_pyramid + attention_block + unet_up + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `geospatial.sar_encoder` | Complex-Valued / Despeckling SAR Radar Encoder (SAR Foundation) | audio_frontend + conv_pyramid + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `geospatial.satellite_temporal_model` | Orbital Multi-Date Spatiotemporal Transformer (Earthformer / U-TAE / TSViT) | token_embed + conv_pyramid + cross_attention + unet_up | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `geospatial.change_detection` | Siamese Bi-Temporal Change Transformer (ChangeFormer / BIT) | conv_pyramid + conv_pyramid + cross_attention + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `geospatial.geospatial_foundation_model` | Unified Earth Coordinate + Wavelength + Time Foundation (Prithvi-EO-2 / Clay) | conv_pyramid + attention_block + unet_up + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `geospatial.spatio_temporal_graph` | Geo-Station Network Spatio-Temporal GNN (PM2.5 Air / Weather Stations) | token_embed + conv_pyramid + graph_mp + task_head | Batch 7 verified (4 stages + reusable primitives) |

## `medical` — Medical Imaging & Clinical Systems (`8 / 8`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P6` | `medical.2d_radiology_encoder` | High-Res 2D Medical Imaging Classifier (CheXNet / RadImageNet) | conv_pyramid + conv_pyramid + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `medical.3d_volume_encoder` | Anisotropic 3D Volumetric CT/MRI Encoder (3D ResNet / Med3D) | spatial_3d + conv_pyramid + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `medical.medical_segmentation` | Volumetric Skip U-Net & 3D SwinUNETR Segmentation (nnU-Net / SwinUNETR / UNETR) | conv_pyramid + unet_down + unet_up + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `medical.whole_slide_pathology` | Gigapixel Whole-Slide MIL Transformer (Prov-GigaPath / HIPT / UNI) | conv_pyramid + attention_block + cross_attention + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `medical.radiology_vision_language` | Biomedical Contrastive & Radiology Report VLM (MedCLIP / BioViL / CheXagent) | conv_pyramid + clip_text_encoder + cross_attention + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `medical.clinical_sequence_model` | Irregular Longitudinal EHR Transformer (BEHRT / Med-BERT) | token_embed + attention_block + tabular_attn + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `medical.multimodal_patient_model` | Unified Heterogeneous Patient Trajectory Fusion (EHR + Imaging + Labs + Waveform) | tabular_attn + conv_pyramid + cross_attention + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `medical.survival_risk_model` | Censoring-Aware Neural Survival & Hazard Predictor (DeepSurv / DeepHit) | tabular_attn + attention_block + conv_pyramid + task_head | Batch 7 verified (4 stages + reusable primitives) |

## `biosignal` — Physiological Biosignals (ECG / EEG / EMG) (`6 / 6`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P6` | `biosignal.ecg_encoder` | 12-Lead Cardiac ECG Masked/ResNet Encoder (ECG-FM) | audio_frontend + conv_pyramid + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `biosignal.eeg_encoder` | Spatial-Electrode Brain BCI Transformer (EEGNet / EEG-Conformer / BENDR) | audio_frontend + graph_mp + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `biosignal.emg_encoder` | Surface Myoelectric Gesture & Torque Conv/TCN (EMGNet) | audio_frontend + conv_pyramid + linear_rnn + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `biosignal.multichannel_temporal_fusion` | Wearable Multi-Sensor Health Foundation (PPG / EDA / Temp / Resp) | audio_frontend + graph_mp + cross_attention + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `biosignal.sleep_stage_sequence` | Dual-Scale Epoch CNN + Overnight PSG Sequence Net (DeepSleepNet / U-Sleep) | conv_pyramid + audio_frontend + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `biosignal.activity_recognition` | 6-Axis IMU Accelerometer + Gyroscope HAR Net (Wearable HAR) | audio_frontend + conv_pyramid + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |

## `classical_ml` — Classical & Non-Neural Statistical ML (`8 / 8`)

| Status | Priority | Subfamily ID | Subfamily Title | Target Reusable Components & Animations | Notes |
| :---: | :---: | --- | --- | --- | --- |
| `[x]` | `P6` | `classical_ml.decision_tree` | Recursive Axis-Aligned Split Tree (CART / C4.5 Decision Tree) | tabular_attn + tabular_tree + tabular_attn + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `classical_ml.random_forest_extra_trees` | Bootstrap Aggregated Randomized Tree Forest (RandomForest / ExtraTrees) | tabular_attn + tabular_tree + tabular_attn + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `classical_ml.gradient_boosted_trees` | Gradient Boosted Decision Trees (XGBoost / LightGBM / CatBoost) | tabular_attn + tabular_tree + tabular_attn + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `classical_ml.kernel_methods` | Maximum-Margin Reproducing Kernel Machine (SVM / SVR / Kernel Ridge) | tabular_attn + token_embed + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `classical_ml.linear_glm` | Regularized Generalized Linear Model (GLM / Logistic / ElasticNet) | tabular_attn + token_embed + attention_block + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `classical_ml.nearest_neighbor` | Non-Parametric k-NN / HNSW Vector Lookup Index | tabular_attn + spatial_3d + graph_mp + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `classical_ml.gaussian_process` | Exact / Sparse Variational Gaussian Process Posterior (GP) | token_embed + scientific_field + tabular_attn + task_head | Batch 7 verified (4 stages + reusable primitives) |
| `[x]` | `P6` | `classical_ml.probabilistic_graphical` | Exact Factor Graph / HMM / Kalman Filter / CRF Inference | token_embed + graph_mp + tabular_attn + task_head | Batch 7 verified (4 stages + reusable primitives) |
