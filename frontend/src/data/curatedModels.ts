export interface CuratedExample {
  label: string
  id: string
  category: 'llm' | 'vision' | 'vlm'
  tag: string
}

export const EXAMPLES: CuratedExample[] = [
  // LLMs
  { label: 'OLMo 3 (Local / Full)', id: 'allenai/Olmo-3-7B-Instruct', category: 'llm', tag: 'LLM' },
  { label: 'SmolLM3 (RoPE / NoPE)', id: 'HuggingFaceTB/SmolLM3-3B', category: 'llm', tag: 'LLM' },
  { label: 'Qwen 3 8B (Dense GQA)', id: 'Qwen/Qwen3-8B', category: 'llm', tag: 'LLM' },
  { label: 'Qwen 3 (QK-Norm)', id: 'Qwen/Qwen3-0.6B', category: 'llm', tag: 'LLM' },
  { label: 'Qwen 2.5 (Dense GQA)', id: 'Qwen/Qwen2.5-1.5B-Instruct', category: 'llm', tag: 'LLM' },
  { label: 'MiniCPM5 (15B-A2.5B MoE)', id: 'openbmb/MiniCPM5-15B-A2.5B', category: 'llm', tag: 'MoE' },
  { label: 'DeepSeek-V3 (MLA + MoE)', id: 'deepseek-ai/DeepSeek-V3', category: 'llm', tag: 'MoE' },
  { label: 'Qwen 3 MoE', id: 'Qwen/Qwen3-30B-A3B', category: 'llm', tag: 'MoE' },
  // Pure Vision Encoders
  { label: 'ViT-Base (Bidirectional)', id: 'google/vit-base-patch16-224', category: 'vision', tag: 'Vision' },
  { label: 'SigLIP-400M (No CLS + MAP)', id: 'google/siglip-so400m-patch14-384', category: 'vision', tag: 'Vision' },
  { label: 'DINOv2 + Registers', id: 'facebook/dinov2-with-registers-base', category: 'vision', tag: 'Vision' },
  // Vision-Language Models (VLMs)
  { label: 'Qwen 4 (35B-A3B)', id: 'Qwen/Qwen4-35B-A3B', category: 'vlm', tag: 'VLM' },
  { label: 'Qwen 4 (35B-A3B FP8)', id: 'Qwen/Qwen4-35B-A3B-FP8', category: 'vlm', tag: 'VLM' },
  { label: 'Qwen 3.5 (0.8B)', id: 'Qwen/Qwen3.5-0.8B', category: 'vlm', tag: 'VLM' },
  { label: 'Qwen2.5-VL (Merger + M-RoPE)', id: 'Qwen/Qwen2.5-VL-7B-Instruct', category: 'vlm', tag: 'VLM' },
  { label: 'Qwen3-VL-MoE (Merger + M-RoPE)', id: 'Qwen/Qwen3-VL-30B-A3B-Instruct', category: 'vlm', tag: 'VLM' },
  { label: 'Mistral Small 3.1 (Pixtral VLM)', id: 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', category: 'vlm', tag: 'VLM' },
  { label: 'LLaVA-1.5 (MLP Projector)', id: 'llava-hf/llava-1.5-7b-hf', category: 'vlm', tag: 'VLM' },
]
