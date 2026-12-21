/**
 * Curated Model Gallery catalog — 100% real Hugging Face repo IDs verified
 * against docs/MODEL_SUPPORT_UNION_ROADMAP.md, curatedModels.ts, and custom showcases.
 */

export type SchematicKind =
  | 'dense_llm'
  | 'moe'
  | 'mla'
  | 'hybrid'
  | 'enc_dec'
  | 'encoder'
  | 'vit'
  | 'cnn'
  | 'vision_det'
  | 'vlm_merger'
  | 'vlm_dual'
  | 'dit'
  | 'unet'
  | 'vae'
  | 'asr'
  | 'audio_codec'
  | 'ts_forecast'
  | 'spatial_3d'

export type GalleryCategory =
  | 'llm'
  | 'moe'
  | 'encoder'
  | 'vision'
  | 'vlm'
  | 'diffusion'
  | 'audio'
  | 'science'

export type GalleryRoleColor = 'weight' | 'act' | 'agg' | 'vision' | 'adapter' | 'io'

export interface GalleryModelItem {
  id: string
  name: string
  org: string
  category: GalleryCategory
  role: GalleryRoleColor
  badge: string
  mechanism: string
  schematic: SchematicKind
  featured?: boolean
  defaultView?: '2d' | '3d'
  defaultPreset?: 1 | 2 | 3
}

export type GalleryCollectionId =
  | 'qwen'
  | 'foundation'
  | 'deepseek_moe'
  | 'vision_vlm'
  | 'diffusion'
  | 'audio_spatial'

export interface GalleryCollection {
  id: GalleryCollectionId
  title: string
  note: string
  role: GalleryRoleColor
}

export const GALLERY_COLLECTIONS: GalleryCollection[] = [
  {
    id: 'qwen',
    title: 'Qwen series',
    note: 'Dense QK-Norm, DeltaNet hybrids, sparse MoE & VLMs',
    role: 'weight',
  },
  {
    id: 'foundation',
    title: 'Foundation LLMs & encoders',
    note: 'OLMo, SmolLM, GPT-2, LFM3, T5, BART, ModernBERT & embeddings',
    role: 'io',
  },
  {
    id: 'deepseek_moe',
    title: 'DeepSeek & MoE',
    note: 'MLA latent compression and sparse routed experts',
    role: 'agg',
  },
  {
    id: 'vision_vlm',
    title: 'Vision & VLMs',
    note: 'ViT, SigLIP, ConvNeXt, SAM, Qwen-VL & LLaVA',
    role: 'vision',
  },
  {
    id: 'diffusion',
    title: 'Diffusion & video',
    note: 'FLUX.1 MMDiT, SDXL, SD 1.5, LTX-Video & VAE',
    role: 'adapter',
  },
  {
    id: 'audio_spatial',
    title: 'Audio & spatial',
    note: 'Whisper, WavLM, MusicGen, ChatTTS, Chronos & 3D',
    role: 'act',
  },
]

export function matchesGalleryCollection(
  item: GalleryModelItem,
  collectionId: GalleryCollectionId,
): boolean {
  switch (collectionId) {
    case 'qwen':
      return item.org === 'Qwen'
    case 'foundation':
      return (item.category === 'llm' || item.category === 'encoder') && item.org !== 'Qwen'
    case 'deepseek_moe':
      return item.category === 'moe'
    case 'vision_vlm':
      return item.category === 'vision' || item.category === 'vlm'
    case 'diffusion':
      return item.category === 'diffusion'
    case 'audio_spatial':
      return item.category === 'audio' || item.category === 'science'
  }
}

export const GALLERY_CATEGORIES: { id: GalleryCategory | 'all'; label: string; role: GalleryRoleColor }[] = [
  { id: 'all', label: 'All Models', role: 'io' },
  { id: 'llm', label: 'LLMs', role: 'weight' },
  { id: 'moe', label: 'MoE & MLA', role: 'agg' },
  { id: 'encoder', label: 'Encoders', role: 'io' },
  { id: 'vision', label: 'Vision', role: 'vision' },
  { id: 'vlm', label: 'VLMs', role: 'adapter' },
  { id: 'diffusion', label: 'Diffusion & Video', role: 'vision' },
  { id: 'audio', label: 'Audio & Speech', role: 'act' },
  { id: 'science', label: 'Time-Series & 3D', role: 'act' },
]

export const GALLERY_MODELS: GalleryModelItem[] = [
  // Dense & Hybrid LLMs
  { id: 'Qwen/Qwen3-0.6B', name: 'Qwen 3 0.6B', org: 'Qwen', category: 'llm', role: 'weight', badge: 'LLM', mechanism: 'GQA 2:1 · QK-Norm · RoPE θ=1M · 40k ctx', schematic: 'dense_llm', featured: true, defaultPreset: 3 },
  { id: 'Qwen/Qwen3-8B', name: 'Qwen 3 8B', org: 'Qwen', category: 'llm', role: 'weight', badge: 'LLM', mechanism: 'Dense GQA · QK-Norm · SwiGLU', schematic: 'dense_llm' },
  { id: 'Qwen/Qwen2.5-1.5B-Instruct', name: 'Qwen 2.5 1.5B', org: 'Qwen', category: 'llm', role: 'weight', badge: 'LLM', mechanism: 'Dense GQA · Tied embeddings', schematic: 'dense_llm' },
  { id: 'allenai/Olmo-3-7B-Instruct', name: 'OLMo 3 7B', org: 'AllenAI', category: 'llm', role: 'weight', badge: 'LLM', mechanism: 'Local / Full alternating attention', schematic: 'hybrid' },
  { id: 'HuggingFaceTB/SmolLM3-3B', name: 'SmolLM3 3B', org: 'HuggingFaceTB', category: 'llm', role: 'weight', badge: 'LLM', mechanism: 'RoPE / NoPE hybrid cadence', schematic: 'hybrid' },
  { id: 'HuggingFaceTB/SmolLM2-1.7B', name: 'SmolLM2 1.7B', org: 'HuggingFaceTB', category: 'llm', role: 'weight', badge: 'LLM', mechanism: 'Compact dense Llama-style GQA', schematic: 'dense_llm' },
  { id: 'openai-community/gpt2', name: 'GPT-2', org: 'OpenAI', category: 'llm', role: 'weight', badge: 'LLM', mechanism: 'Classic Pre-LN MHA · Learned pos', schematic: 'dense_llm' },
  { id: 'Qwen/Qwen3-Next-80B-A3B-Instruct', name: 'Qwen 3 Next 80B-A3B', org: 'Qwen', category: 'llm', role: 'weight', badge: 'Hybrid', mechanism: 'Gated DeltaNet + sparse MoE', schematic: 'hybrid' },
  { id: 'LiquidAI/LFM3-1.7B', name: 'LFM3 1.7B', org: 'LiquidAI', category: 'llm', role: 'weight', badge: 'Hybrid', mechanism: 'Causal conv + attention hybrid', schematic: 'hybrid' },

  // MoE & MLA
  { id: 'deepseek-ai/DeepSeek-V3', name: 'DeepSeek-V3', org: 'DeepSeek', category: 'moe', role: 'agg', badge: 'MLA + MoE', mechanism: 'Latent attention · 256 routed + 1 shared', schematic: 'mla', featured: true },
  { id: 'deepseek-ai/DeepSeek-R1', name: 'DeepSeek-R1', org: 'DeepSeek', category: 'moe', role: 'agg', badge: 'MLA + MoE', mechanism: 'Reasoning MLA + fine-grained MoE', schematic: 'mla' },
  { id: 'Qwen/Qwen3-30B-A3B', name: 'Qwen 3 30B-A3B', org: 'Qwen', category: 'moe', role: 'agg', badge: 'MoE', mechanism: '128 experts · Top-8 · QK-Norm', schematic: 'moe', featured: true },
  { id: 'openbmb/MiniCPM5-15B-A2.5B', name: 'MiniCPM5 15B-A2.5B', org: 'OpenBMB', category: 'moe', role: 'agg', badge: 'MoE', mechanism: 'Sparse MoE · 2.5B active', schematic: 'moe' },
  { id: 'openai/gpt-oss-20b', name: 'GPT-OSS 20B', org: 'OpenAI', category: 'moe', role: 'agg', badge: 'MoE', mechanism: 'Open-weight sparse MoE decoder', schematic: 'moe' },

  // Encoders & Seq2Seq
  { id: 'google-t5/t5-base', name: 'T5 Base', org: 'Google', category: 'encoder', role: 'io', badge: 'Enc-Dec', mechanism: 'Bidirectional encoder + cross-attn decoder', schematic: 'enc_dec' },
  { id: 'facebook/bart-large-cnn', name: 'BART Large CNN', org: 'Meta', category: 'encoder', role: 'io', badge: 'Enc-Dec', mechanism: 'Denoising encoder-decoder bridge', schematic: 'enc_dec' },
  { id: 'answerdotai/ModernBERT-base', name: 'ModernBERT Base', org: 'Answer.AI', category: 'encoder', role: 'io', badge: 'Encoder', mechanism: 'RoPE · Local/global alternating attn', schematic: 'encoder' },
  { id: 'BAAI/bge-m3', name: 'BGE-M3', org: 'BAAI', category: 'encoder', role: 'io', badge: 'Encoder', mechanism: 'Dense/sparse multilingual retrieval', schematic: 'encoder' },
  { id: 'nomic-ai/nomic-embed-text-v1.5', name: 'Nomic Embed v1.5', org: 'Nomic', category: 'encoder', role: 'io', badge: 'Encoder', mechanism: 'RoPE bidirectional SwiGLU encoder', schematic: 'encoder' },
  { id: 'sentence-transformers/all-MiniLM-L6-v2', name: 'all-MiniLM-L6-v2', org: 'SentenceTransformers', category: 'encoder', role: 'io', badge: 'Encoder', mechanism: '6-layer Post-LN embedding stack', schematic: 'encoder' },

  // Pure Vision
  { id: 'google/vit-base-patch16-224', name: 'ViT-Base 16/224', org: 'Google', category: 'vision', role: 'vision', badge: 'Vision', mechanism: '16x16 patches · Bidirectional ViT', schematic: 'vit', defaultView: '3d', defaultPreset: 2 },
  { id: 'google/siglip-so400m-patch14-384', name: 'SigLIP 400M', org: 'Google', category: 'vision', role: 'vision', badge: 'Vision', mechanism: 'No CLS token · MAP attention pool', schematic: 'vit' },
  { id: 'facebook/dinov2-with-registers-base', name: 'DINOv2 + Registers', org: 'Meta', category: 'vision', role: 'vision', badge: 'Vision', mechanism: 'Self-supervised ViT with registers', schematic: 'vit' },
  { id: 'microsoft/swin-base-patch4-window7-224', name: 'Swin Base', org: 'Microsoft', category: 'vision', role: 'vision', badge: 'Vision', mechanism: 'Shifted-window spatial pyramid', schematic: 'vit' },
  { id: 'facebook/convnext-base-224-22k', name: 'ConvNeXt Base', org: 'Meta', category: 'vision', role: 'vision', badge: 'CNN', mechanism: '7x7 depthwise ConvNet + LayerNorm', schematic: 'cnn' },
  { id: 'microsoft/resnet-50', name: 'ResNet-50', org: 'Microsoft', category: 'vision', role: 'vision', badge: 'CNN', mechanism: 'Residual bottleneck conv pyramid', schematic: 'cnn' },
  { id: 'facebook/detr-resnet-50', name: 'DETR ResNet-50', org: 'Meta', category: 'vision', role: 'vision', badge: 'Detection', mechanism: 'CNN backbone + object query decoder', schematic: 'vision_det' },
  { id: 'facebook/sam-vit-base', name: 'SAM ViT-Base', org: 'Meta', category: 'vision', role: 'vision', badge: 'Segment', mechanism: 'Windowed ViT + prompt mask decoder', schematic: 'vision_det' },
  { id: 'depth-anything/Depth-Anything-V2-Small-hf', name: 'Depth Anything V2', org: 'DepthAnything', category: 'vision', role: 'vision', badge: 'Depth', mechanism: 'DINOv2 encoder + DPT depth head', schematic: 'vision_det' },

  // Vision-Language Models (VLMs)
  { id: 'Qwen/Qwen4-35B-A3B', name: 'Qwen 4 35B-A3B', org: 'Qwen', category: 'vlm', role: 'adapter', badge: 'VLM', mechanism: 'Gated DeltaNet + 256-expert MoE + Merger', schematic: 'vlm_merger', featured: true },
  { id: 'Qwen/Qwen4-35B-A3B-FP8', name: 'Qwen 4 35B-A3B FP8', org: 'Qwen', category: 'vlm', role: 'adapter', badge: 'VLM FP8', mechanism: 'Quantized FP8 scales + spatial merger', schematic: 'vlm_merger' },
  { id: 'Qwen/Qwen3.5-0.8B', name: 'Qwen 3.5 0.8B', org: 'Qwen', category: 'vlm', role: 'adapter', badge: 'VLM', mechanism: 'Compact multimodal hybrid decoder', schematic: 'vlm_merger' },
  { id: 'Qwen/Qwen2.5-VL-7B-Instruct', name: 'Qwen2.5-VL 7B', org: 'Qwen', category: 'vlm', role: 'adapter', badge: 'VLM', mechanism: '2x2 spatial merger + M-RoPE', schematic: 'vlm_merger', defaultPreset: 2 },
  { id: 'Qwen/Qwen3-VL-30B-A3B-Instruct', name: 'Qwen3-VL 30B-A3B', org: 'Qwen', category: 'vlm', role: 'adapter', badge: 'VLM MoE', mechanism: 'Dynamic ViT + merger + sparse MoE', schematic: 'vlm_merger' },
  { id: 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', name: 'Mistral Small 3.1', org: 'Mistral', category: 'vlm', role: 'adapter', badge: 'VLM', mechanism: 'Pixtral vision tower + Mistral 24B', schematic: 'vlm_merger' },
  { id: 'llava-hf/llava-1.5-7b-hf', name: 'LLaVA-1.5 7B', org: 'LLaVA', category: 'vlm', role: 'adapter', badge: 'VLM', mechanism: 'CLIP ViT + 2-layer MLP projector', schematic: 'vlm_merger' },
  { id: 'HuggingFaceTB/SmolVLM2-2.2B-Instruct', name: 'SmolVLM2 2.2B', org: 'HuggingFaceTB', category: 'vlm', role: 'adapter', badge: 'VLM', mechanism: 'Pixel-unshuffle vision connector', schematic: 'vlm_merger' },
  { id: 'microsoft/Florence-2-base', name: 'Florence-2 Base', org: 'Microsoft', category: 'vlm', role: 'adapter', badge: 'VLM', mechanism: 'DaViT + seq2seq vision-text bridge', schematic: 'vlm_dual' },
  { id: 'openai/clip-vit-large-patch14', name: 'CLIP ViT-L/14', org: 'OpenAI', category: 'vlm', role: 'adapter', badge: 'Dual Enc', mechanism: 'Contrastive image + text towers', schematic: 'vlm_dual' },
  { id: 'Salesforce/blip-image-captioning-base', name: 'BLIP Base', org: 'Salesforce', category: 'vlm', role: 'adapter', badge: 'Q-Former', mechanism: 'Cross-attention image caption bridge', schematic: 'vlm_dual' },

  // Diffusion & Video
  { id: 'black-forest-labs/FLUX.1-dev', name: 'FLUX.1 dev', org: 'Black Forest Labs', category: 'diffusion', role: 'vision', badge: 'MMDiT', mechanism: 'Dual/single-stream DiT + Flow Matching + VAE', schematic: 'dit', featured: true },
  { id: 'stabilityai/stable-diffusion-xl-base-1.0', name: 'SDXL Base 1.0', org: 'Stability AI', category: 'diffusion', role: 'vision', badge: 'U-Net', mechanism: 'Dual CLIP + asymmetric latent U-Net', schematic: 'unet', featured: true },
  { id: 'stable-diffusion-v1-5/stable-diffusion-v1-5', name: 'Stable Diffusion 1.5', org: 'SD v1.5', category: 'diffusion', role: 'vision', badge: 'U-Net', mechanism: 'CLIP-L + multi-scale skip U-Net + VAE', schematic: 'unet' },
  { id: 'madebyollin/sdxl-vae-fp16-fix', name: 'SDXL VAE', org: 'Community', category: 'diffusion', role: 'vision', badge: 'VAE', mechanism: 'Continuous 8x spatial latent codec', schematic: 'vae' },
  { id: 'Lightricks/LTX-Video', name: 'LTX-Video', org: 'Lightricks', category: 'diffusion', role: 'vision', badge: 'Video DiT', mechanism: '3D causal VAE + spatiotemporal DiT', schematic: 'dit' },
  { id: 'facebook/sam2.1-hiera-base-plus', name: 'SAM 2.1 Hiera', org: 'Meta', category: 'vision', role: 'vision', badge: 'Video Seg', mechanism: 'Streaming memory attention backbone', schematic: 'vision_det' },

  // Audio & Speech
  { id: 'openai/whisper-large-v3-turbo', name: 'Whisper v3 Turbo', org: 'OpenAI', category: 'audio', role: 'act', badge: 'ASR', mechanism: 'Mel encoder + pruned seq2seq decoder', schematic: 'asr', featured: true },
  { id: 'openai/whisper-small', name: 'Whisper Small', org: 'OpenAI', category: 'audio', role: 'act', badge: 'ASR', mechanism: 'Conv mel stem + cross-attn decoder', schematic: 'asr' },
  { id: 'microsoft/wavlm-large', name: 'WavLM Large', org: 'Microsoft', category: 'audio', role: 'act', badge: 'Audio SSL', mechanism: 'Waveform CNN + gated relative attn', schematic: 'audio_codec' },
  { id: 'facebook/wav2vec2-base-960h', name: 'Wav2Vec2 Base', org: 'Meta', category: 'audio', role: 'act', badge: 'Audio SSL', mechanism: 'Raw waveform Conv1d + CTC head', schematic: 'audio_codec' },
  { id: 'facebook/musicgen-small', name: 'MusicGen Small', org: 'Meta', category: 'audio', role: 'act', badge: 'Music AR', mechanism: 'EnCodec RVQ tokens + AR transformer', schematic: 'audio_codec' },
  { id: '2Noise/ChatTTS', name: 'ChatTTS', org: '2Noise', category: 'audio', role: 'act', badge: 'TTS', mechanism: 'DVAE codec + autoregressive speech', schematic: 'audio_codec', featured: true },
  { id: 'kyutai/mimi', name: 'Mimi Codec', org: 'Kyutai', category: 'audio', role: 'act', badge: 'RVQ Codec', mechanism: 'Streaming neural audio RVQ tokenizer', schematic: 'audio_codec' },

  // Time-Series & 3D
  { id: 'amazon/chronos-2', name: 'Chronos-2', org: 'Amazon', category: 'science', role: 'act', badge: 'Time-Series', mechanism: 'Encoder forecaster on tokenized series', schematic: 'ts_forecast' },
  { id: 'amazon/chronos-bolt-base', name: 'Chronos-Bolt Base', org: 'Amazon', category: 'science', role: 'act', badge: 'Time-Series', mechanism: 'Multi-step patch quantile forecaster', schematic: 'ts_forecast' },
  { id: 'facebook/VGGT-1B', name: 'VGGT-1B', org: 'Meta', category: 'science', role: 'act', badge: 'Spatial 3D', mechanism: 'Multi-view geometry transformer', schematic: 'spatial_3d' },
  { id: 'stabilityai/TripoSR', name: 'TripoSR', org: 'Stability AI', category: 'science', role: 'act', badge: '3D Mesh', mechanism: 'Single-image triplane reconstruction', schematic: 'spatial_3d' },
]
