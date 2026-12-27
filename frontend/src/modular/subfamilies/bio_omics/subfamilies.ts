import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "bio_omics.protein_language_model",
    "domainFamily": "bio_omics",
    "title": "Evolutionary Protein Sequence & Multi-Track LM (ESM-2 / ESM-C / ESM3 / ProGen2)",
    "priority": "P5",
    "status": "verified_template",
    "compatibilityAliases": [
      "science.protein_language_model"
    ],
    "generativeParadigms": [
      "generative.autoregressive",
      "generative.discrete_diffusion"
    ],
    "trainingObjectives": [
      "objective.masked_token_prediction"
    ],
    "taskHeads": [
      "head.molecular_coordinates",
      "head.sequence_classification"
    ],
    "modelTypes": [
      "esm",
      "esm2",
      "esmc",
      "esm3",
      "progen2",
      "prott5",
      "protbert",
      "molformer"
    ],
    "architectures": [
      "EsmForMaskedLM",
      "EsmModel",
      "ESM3Model",
      "ESMCModel",
      "ProGenForCausalLM"
    ],
    "configKeys": [
      "token_dropout",
      "mask_token_id"
    ],
    "tensorPatterns": [
      "esm\\.embeddings",
      "encoder\\.layer",
      "contact_head"
    ],
    "pipelineTags": [
      "fill-mask"
    ],
    "repoKeywords": [
      "esm",
      "esm2",
      "esmc",
      "esm3",
      "progen2",
      "prot_bert",
      "protbert",
      "molformer"
    ],
    "stages": [
      {
        "id": "bio_embed",
        "label": "Amino-Acid Token Vocabulary & Structural / ESM RoPE Stem",
        "badge": "RESIDUE + ROPE",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_aa, D]",
        "formula": "H_0 = ResidueEmbed(seq_aa) [20 standard + special mask/chain tokens]",
        "summary": "Tokenizes 1D primary amino-acid sequences cleanly at single-residue resolution with rotary positional coordinates.",
        "subModules": [
          "20-AA Vocabulary",
          "Mask/Chain Tokens",
          "Pre-Attn Norm"
        ],
        "tensorPatterns": [
          "esm\\.embeddings",
          "embeddings"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "bio_trunk",
        "label": "Bidirectional Evolutionary Protein Transformer (ESM-2 / ESM-C)",
        "badge": "ESM-2 TRANSFORMER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, L_aa, D]",
        "formula": "H_L = BidirRoPE_SwiGLU_L(H_0)",
        "summary": "Captures co-evolutionary residue couplings across hundreds of amino acids, implicitly learning secondary helices and 3D folding contacts.",
        "subModules": [
          "Protein Rotary MHSA",
          "Co-Evolution Attention Map",
          "SwiGLU / GELU FFN"
        ],
        "tensorPatterns": [
          "esm\\.encoder\\.layer",
          "transformer\\.blocks"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 33,
        "edgesFrom": [
          "bio_embed"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)",
        "subSteps": [
          {
            "id": "bio_rotary",
            "label": "Residue Self-Attention (RoPE)",
            "badge": "ATTN",
            "formula": "Z = MHA_RoPE(AminoSeq)",
            "shapeExpr": "[B, L_res, D_enc]",
            "summary": "Models long-range co-evolutionary contacts across amino acid chains."
          },
          {
            "id": "bio_ffn",
            "label": "Residue Feed-Forward MLP",
            "badge": "FFN",
            "formula": "H = FFN(LN(Z)) + Z",
            "shapeExpr": "[B, L_res, D_ffn]",
            "summary": "Refines per-residue structural embeddings."
          }
        ]
      },
      {
        "id": "bio_contact",
        "label": "Symmetric Attention Contact-Map & Epistatic Context Bridge",
        "badge": "CONTACT BRIDGE",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[B, L_aa, L_aa]",
        "formula": "P_contact = SymmetricAPC(Linear(AttnHeads_{1..L, 1..H}))",
        "summary": "Symmetrizes and applies Average Product Correction (APC) across attention maps to expose pairwise 3D spatial residue proximities.",
        "subModules": [
          "Head Map Symmetrize",
          "APC Evolutionary Denoise",
          "Pairwise Proximity Clue"
        ],
        "tensorPatterns": [
          "contact_head"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 1,
        "edgesFrom": [
          "bio_trunk"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "bio_head",
        "label": "Masked Amino-Acid Logits, Variant Fitness & Function Readout Head",
        "badge": "AA LOGITS / FITNESS",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_aa, 33]",
        "formula": "P(AA_i | seq) = Softmax(LM_Head(H_L)); dFitness = logP(mut) - logP(wt)",
        "summary": "Scores zero-shot mutation fitness effects, evolutionary likelihoods, and per-residue/protein property predictions.",
        "subModules": [
          "LM Masked AA Head",
          "Zero-Shot Variant Delta",
          "Function / Contact Out"
        ],
        "tensorPatterns": [
          "lm_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "bio_contact"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "bio_omics.protein_structure_prediction",
    "domainFamily": "bio_omics",
    "title": "Pairformer & SE(3) All-Atom Protein Folding (AlphaFold2/3 / ESMFold2 / Boltz-1)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.molecular_coordinates"
    ],
    "modelTypes": [
      "esmfold",
      "esmfold2",
      "alphafold2",
      "alphafold3",
      "boltz1",
      "rosettafold"
    ],
    "architectures": [
      "EsmForProteinFolding",
      "ESMFold2",
      "AlphaFold3Model",
      "BoltzModel"
    ],
    "configKeys": [
      "pairwise_hidden_size",
      "esmfold_config"
    ],
    "tensorPatterns": [
      "trunk\\.blocks",
      "pair_to_single",
      "structure_module",
      "tri_mul",
      "ipa"
    ],
    "repoKeywords": [
      "esmfold",
      "alphafold",
      "boltz",
      "rosettafold",
      "boltz-1",
      "boltz-2",
      "chai-1"
    ],
    "stages": [
      {
        "id": "fold_in",
        "label": "Single Sequence / MSA Representation + Pairwise Residue Matrix Init",
        "badge": "SINGLE + PAIR INIT",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L, D_s], [B, L, L, D_z]",
        "formula": "s_i, z_{ij} = Emb(seq) + RelPos(i - j) [+ TemplateTorsion]",
        "summary": "Constructs 1D sequence representations AND the 2D N x N pairwise distance-orientation grid z_{ij} encoding residue pairs.",
        "subModules": [
          "1D Residue Track",
          "2D Pair Matrix z_{ij}",
          "Relative Chain Offset"
        ],
        "tensorPatterns": [
          "input_embedder",
          "relpos"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "fold_pair",
        "label": "Pairformer / Evoformer Triangle Multiplicative Update & Triangle Attention",
        "badge": "PAIRFORMER TRIANGLE",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[B, L, L, D_z]",
        "formula": "z_{ij} += OutgoingTriangle(z_{ik}, z_{jk}) + TriAttnStartingNode(z_{ij}) + SingleUpdate(s)",
        "summary": "Enforces 3D Euclidean triangle inequality consistency across residue triples (i, j, k) via O(L^3) triangular multiplicative updates and attention.",
        "subModules": [
          "Outgoing/Incoming Triangle",
          "Row/Col Triangle Attn",
          "Pair-Biased Single Attn"
        ],
        "tensorPatterns": [
          "evoformer",
          "pairformer",
          "trunk"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_blocks",
        "defaultRepeatCount": 48,
        "edgesFrom": [
          "fold_in"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "fold_ipa",
        "label": "SE(3) Invariant Point Attention (IPA) or All-Atom Diffusion Frame Module",
        "badge": "IPA / ATOM DIFFUSION",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, L_atoms, 3]",
        "formula": "Frame_i = (R_i, t_i) updated via IPA(s_i, z_{ij}, Frame_i) [or DiffusionAtomDiT]",
        "summary": "Refines rigid peptide backbone frames (N-CA-C) and all heavy side-chain/ligand coordinates strictly equivariant to global 3D rotations & translations.",
        "subModules": [
          "SE(3) Backbone Frames",
          "Invariant Point Attn / DiT",
          "Side-Chain Torsion / All-Atom"
        ],
        "tensorPatterns": [
          "structure_module",
          "diffusion_module",
          "ipa"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 8,
        "edgesFrom": [
          "fold_pair"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "fold_head",
        "label": "All-Atom 3D Coordinates, pLDDT Local Confidence & PAE Matrix Head",
        "badge": "3D ATOM + PLDDT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_atoms, 3] + [B, L, L]",
        "formula": "XYZ_atoms, pLDDT_i, PAE_{ij} = StructureConfidenceHeads(s_i, z_{ij}, XYZ)",
        "summary": "Outputs atomic 3D PDB/mmCIF protein-complex coordinates paired with per-residue pLDDT accuracy and pairwise aligned error (PAE).",
        "subModules": [
          "Heavy Atom 3D Coords",
          "pLDDT Confidence [0-100]",
          "Pairwise PAE Error"
        ],
        "tensorPatterns": [
          "confidence_head",
          "plddt_head",
          "pae_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "fold_ipa"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "bio_omics.protein_diffusion_and_design",
    "domainFamily": "bio_omics",
    "title": "SE(3) Backbone Diffusion & Generative Protein Design (RFdiffusion / Proteina)",
    "priority": "P5",
    "status": "declarative_preview",
    "compatibilityAliases": [
      "bio_omics.protein_design_generation"
    ],
    "generativeParadigms": [
      "generative.diffusion_score",
      "generative.flow_matching"
    ],
    "taskHeads": [
      "head.molecular_coordinates"
    ],
    "modelTypes": [
      "rfdiffusion",
      "proteina",
      "protein_generator"
    ],
    "architectures": [
      "RFdiffusionModel",
      "RFD4ProteinaModel"
    ],
    "diffusersClasses": [
      "RFD4ProteinaTransformer",
      "RFD4ProteinaAutoencoder"
    ],
    "tensorPatterns": [
      "frame_denoiser",
      "igso3",
      "motif_embed"
    ],
    "repoKeywords": [
      "rfdiffusion",
      "proteina",
      "protein-design"
    ],
    "stages": [
      {
        "id": "pdes_in",
        "label": "Motif Scaffolding + Rigid Frame Noise Trajectory State (RFDiffusion / Chroma)",
        "badge": "NOISY BACKBONE SE(3)",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[B, L_aa, 4+3]",
        "formula": "T_t = (R_t in SO(3) [IGSO3_Noise], x_t in R^3 [GaussianNoise], motif_mask)",
        "summary": "Initializes noisy 3D N-CA-C rigid backbone frames across SO(3) x R^3 while pinning optional conserved functional catalytic motifs.",
        "subModules": [
          "SO(3) IGSO3 Rotation Noise",
          "R^3 Translation Noise",
          "Optional Motif Scaffolding"
        ],
        "tensorPatterns": [
          "preprocess",
          "motif_embed"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "width D_enc"
      },
      {
        "id": "pdes_time",
        "label": "SO(3) x R^3 Joint Backbone Denoising Schedule",
        "badge": "SE(3) TIME SCHED",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_emb = TimestepMLP(t_noise) [Coupled Translation + Rotation Score Schedule]",
        "summary": "Schedules variance-preserving coordinate denoising alongside Riemannian IGSO(3) angular score scaling.",
        "subModules": [
          "Riemannian IGSO3 Scale",
          "Translation Beta Schedule",
          "Step Conditioning"
        ],
        "tensorPatterns": [
          "time_embed"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "pdes_den",
        "label": "SE(3)-Equivariant Structure-Module / IPA Reverse Denoiser Stack",
        "badge": "SE(3) IPA DENOISER",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[B, L_aa, D]",
        "formula": "R_hat_0, x_hat_0 = SE3Transformer_or_IPA_Blocks(T_t, T_{t-selfcond}, t_emb)",
        "summary": "Iteratively refines self-consistent alpha-helices, beta-sheets, and binder interfaces over 50..200 reverse geometric steps with self-conditioning.",
        "subModules": [
          "Self-Conditioning Pair",
          "SE(3) Equivariant IPA",
          "Symmetry Oligomer Force"
        ],
        "tensorPatterns": [
          "denoiser",
          "simulator"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_blocks",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "pdes_in",
          "pdes_time"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "pdes_out",
        "label": "De-Novo Designed 3D Backbone Skeleton -> Sequence-Design Ready",
        "badge": "DE-NOVO BACKBONE",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_aa, 4, 3]",
        "formula": "Backbone_N_CA_C_O = ReverseStep(T_t -> T_0)",
        "summary": "Produces novel realistic target-binding protein backbones ready for inverse folding (ProteinMPNN) and wet-lab validation.",
        "subModules": [
          "Backbone N-CA-C-O",
          "Secondary Struct Valid",
          "Binder / Scaffold Export"
        ],
        "tensorPatterns": [
          "out_proj"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "pdes_den"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "bio_omics.protein_inverse_folding",
    "domainFamily": "bio_omics",
    "title": "Structure-to-Sequence Inverse Folding (ProteinMPNN / ESM-IF)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "modelTypes": [
      "proteinmpnn",
      "esm_if"
    ],
    "architectures": [
      "ProteinMPNNModel",
      "ESMIFModel"
    ],
    "tensorPatterns": [
      "W_e",
      "encoder_layers",
      "decoder_layers",
      "gvp"
    ],
    "repoKeywords": [
      "proteinmpnn",
      "esm-if",
      "inverse-folding"
    ],
    "stages": [
      {
        "id": "invf_geom",
        "label": "3D Backbone Internal Geometry, Dihedrals & K-NN Contact Graph",
        "badge": "3D BACKBONE GRAPH",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[|V_aa|, D_geom], [|E_knn|, D_e]",
        "formula": "E_ij = RBF(||CA_i - CA_j||) + AtomDist(N,CA,C,O,CB) + Dihedral(phi,psi,omega)",
        "summary": "Constructs an SE(3)-invariant 3D k-NN structural neighborhood graph over heavy backbone coordinates with radial distances and frame orientations.",
        "subModules": [
          "Inter-Atom RBF Distances",
          "Backbone Dihedral Angles",
          "k-NN Spatial Neighbors"
        ],
        "tensorPatterns": [
          "features"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "invf_mp",
        "label": "Structure-Conditioned ProteinMPNN / ESM-IF Graph Encoder Stack",
        "badge": "PROTEINMPNN ENC",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|V_aa|, D]",
        "formula": "h_e, h_v = EdgeUpdate(h_e, h_v, h_u) -> NodeAgg(h_v, sum_u h_e)",
        "summary": "Propagates rigid steric packing constraints and hydrogen-bond geometry across 3D structural neighbors without any prior sequence identity.",
        "subModules": [
          "Backbone Edge MP",
          "Steric Packing Context",
          "3D Structure Enc Norm"
        ],
        "tensorPatterns": [
          "encoder_layers"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_encoder_layers",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "invf_geom"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "invf_ar",
        "label": "Order-Agnostic Random-Permutation Autoregressive Sequence Decoder",
        "badge": "RANDOM-ORDER DEC",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[|V_aa|, D]",
        "formula": "h_dec_i = DecoderMP(h_v_i, {KnownAA_u : perm(u) < perm(i)})",
        "summary": "Reveals previously sampled side-chain amino-acid identities across random decoding orders so buries and salt-bridges match cooperatively.",
        "subModules": [
          "Random Chain Permute",
          "Revealed Neighbor AA",
          "Sidechain Compatibility"
        ],
        "tensorPatterns": [
          "decoder_layers"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "invf_mp"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "invf_dec",
        "label": "20-Amino-Acid Probability Logits & Thermostable Sequence Sampler",
        "badge": "AA DESIGN LOGITS",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[|V_aa|, 20]",
        "formula": "P(AA_i | Backbone, AA_ctx) = Softmax(W_out * h_dec_i / Temp)",
        "summary": "Samples high-yield, soluble amino acid sequences guaranteed to fold tightly into the given target 3D protein structure.",
        "subModules": [
          "Temperature Scaling",
          "20-AA Vocabulary Head",
          "Tied Homomer Design"
        ],
        "tensorPatterns": [
          "W_out"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "invf_ar"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "bio_omics.dna_genomic_language_model",
    "domainFamily": "bio_omics",
    "title": "Long-Context & RC-Equivariant DNA Foundation LM (Evo 2 / HyenaDNA / DNABERT-2 / Caduceus)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.autoregressive"
    ],
    "trainingObjectives": [
      "objective.masked_token_prediction",
      "objective.causal_next_token"
    ],
    "taskHeads": [
      "head.sequence_classification",
      "head.token_classification"
    ],
    "modelTypes": [
      "dnabert",
      "dnabert2",
      "nucleotide_transformer",
      "hyenadna",
      "caduceus",
      "evo2",
      "enformer"
    ],
    "architectures": [
      "Evo2ForCausalLM",
      "HyenaDNAForCausalLM",
      "CaduceusForMaskedLM",
      "EsmForMaskedLM_DNA"
    ],
    "tensorPatterns": [
      "hyena",
      "rc_equiv",
      "bi_mamba",
      "striped_hyena"
    ],
    "repoKeywords": [
      "evo2",
      "hyenadna",
      "caduceus",
      "dnabert-2",
      "nucleotide-transformer",
      "enformer",
      "evo-1",
      "dnabert"
    ],
    "stages": [
      {
        "id": "dna_tok",
        "label": "Single-Nucleotide (A,C,G,T,N) / K-Mer / Genomic BPE Tokenizer",
        "badge": "DNA / RNA STEM",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_bp, D]",
        "formula": "E_0 = NucleotideEmbed(seq_dna) [+ ReverseComplementNorm]",
        "summary": "Embeds up to 1-million base-pair chromosomal tracks without quadratic attention bottlenecks (Evo 2 / HyenaDNA / NucleotideTransformer).",
        "subModules": [
          "Single-Base / K-Mer Emb",
          "1M-bp Context Framing",
          "Strand Tag Support"
        ],
        "tensorPatterns": [
          "backbone\\.embeddings",
          "word_embeddings"
        ],
        "previewKind": "causal",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "dna_hyena",
        "label": "Implicit Long-Convolution StripedHyena / Mamba Genomic Operators",
        "badge": "HYENA / SSM GENOME",
        "opKind": "ssm",
        "componentKind": "ssm_scan",
        "shapeExpr": "[B, L_bp, D]",
        "formula": "y = (x *_FFT h_implicit(t))_gate * x_proj [O(L log L) across 1M bp]",
        "summary": "Uses exponentially decaying FFT-parameterized implicit filters and data-controlled gating to sweep entire operons and enhancers at single-bp resolution.",
        "subModules": [
          "Implicit FFT Long Conv",
          "Gated Linear Modulation",
          "O(L log L) Mega-Context"
        ],
        "tensorPatterns": [
          "blocks",
          "hyena",
          "mixer"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 32,
        "edgesFrom": [
          "dna_tok"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "dna_attn",
        "label": "Sparse Global Rotary Attention Interleaved Anchors",
        "badge": "GLOBAL ROPE ANCHOR",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, L_bp, D]",
        "formula": "H_attn = RoPE_GQA_Periodic(H_hyena)",
        "summary": "Interleaves periodic rotary self-attention layers every few Hyena/SSM stages for exact long-range enhancer-promoter loop recall.",
        "subModules": [
          "Periodic RoPE GQA",
          "Enhancer-Promoter Link",
          "Hyena-Attn Residual"
        ],
        "tensorPatterns": [
          "self_attn"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "dna_hyena"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "dna_head",
        "label": "Base-Resolution Nucleotide Generation, Variant & Chromatin Head",
        "badge": "GENOME / CHROMATIN",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_bp, V_or_Tracks]",
        "formula": "logits = Linear(H); Epigenetics = TaskHead(H)",
        "summary": "Generates synthetic genomes/promoters or predicts splice sites, variant pathogenicity, and transcription factor binding.",
        "subModules": [
          "Base / Mask Logits",
          "Zero-Shot Mutation Effect",
          "Chromatin Peak Head"
        ],
        "tensorPatterns": [
          "lm_head",
          "unembed"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "dna_attn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "bio_omics.single_cell_foundation_model",
    "domainFamily": "bio_omics",
    "title": "Non-Sequential Cellular Gene Expression Transformer (scGPT / Geneformer / scFoundation)",
    "priority": "P5",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_reconstruction"
    ],
    "taskHeads": [
      "head.sequence_classification",
      "head.embedding_pooling"
    ],
    "modelTypes": [
      "scgpt",
      "geneformer",
      "scfoundation",
      "nicheformer"
    ],
    "architectures": [
      "ScGPTModel",
      "GeneformerForSequenceClassification"
    ],
    "tensorPatterns": [
      "gene_encoder",
      "value_encoder",
      "mvc_decoder"
    ],
    "repoKeywords": [
      "scgpt",
      "geneformer",
      "scfoundation",
      "single-cell"
    ],
    "stages": [
      {
        "id": "sc_tok",
        "label": "Non-Zero Expressed Gene Identity + Binned Count Value Tokenizer",
        "badge": "GENE + EXPR TOKEN",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, N_genes_expr, D]",
        "formula": "E_g = GeneID_Embed(g) + ExpressionBinMLP(x_g) [+ Tissue/AssayPrompt]",
        "summary": "Represents each cell cleanly as an unordered bag (or expression-sorted list) of active genes paired with continuous/binned RNA transcript counts.",
        "subModules": [
          "Gene Vocabulary Lookup",
          "Binned Expression Value",
          "Zero-Dropout Compression"
        ],
        "tensorPatterns": [
          "gene_encoder",
          "value_encoder"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "sc_attn",
        "label": "Permutation-Invariant Gene Co-Expression Attention Stack (scGPT/Geneformer)",
        "badge": "GENE CO-EXPR ATTN",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_genes_expr, D]",
        "formula": "H = TransformerEncoder_L([CLS_cell ; E_{g_1..g_K}])",
        "summary": "Learns context-dependent gene-gene regulatory networks dynamically without any artificial chromosome position ordering.",
        "subModules": [
          "Zero-Order-Bias MHSA",
          "Conditioned Cell Prompt",
          "Gene Pathway FFN"
        ],
        "tensorPatterns": [
          "transformer_encoder"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "nlayers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "sc_tok"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "sc_cell",
        "label": "Cell-State Latent Bottleneck & Batch/Perturbation Contrastive Align",
        "badge": "CELL STATE LATENT",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, D_cell]",
        "formula": "z_cell = BatchCorrectedCellPool(H[CLS])",
        "summary": "Extracts batch-invariant cellular state representations supporting zero-shot donor alignment and perturbation conditioning.",
        "subModules": [
          "CLS Cell Pooling",
          "Donor Batch Correction",
          "Perturb Shift Latent"
        ],
        "tensorPatterns": [
          "cell_emb",
          "cls_decoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "sc_attn"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "sc_head",
        "label": "Masked Expression Recovery, Cell-Type & Perturbation Prediction Head",
        "badge": "CELL / PERTURB HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_genes+C_types]",
        "formula": "x_hat_g = ExprDecoder(H_g, z_cell); CellType = ClsHead(z_cell)",
        "summary": "Annotates cell atlases, imputes dropout transcripts, and predicts post-CRISPR/drug gene expression shifts.",
        "subModules": [
          "Count / Zero-Inflated Out",
          "Cell-Type Annotation",
          "In-Silico Knockdown"
        ],
        "tensorPatterns": [
          "decoder",
          "cls_decoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "sc_cell"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "bio_omics.molecular_equivariant_model",
    "domainFamily": "bio_omics",
    "title": "SE(3)-Equivariant Interatomic Potential & Irrep GNN (MACE / EquiformerV2 / NequIP)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.molecular_coordinates",
      "head.graph_property"
    ],
    "modelTypes": [
      "mace",
      "equiformerv2",
      "nequip",
      "allegro",
      "schnet",
      "mattergen"
    ],
    "architectures": [
      "MACEModel",
      "EquiformerV2Model",
      "SchNetModel"
    ],
    "tensorPatterns": [
      "spherical_harmonics",
      "tensor_product",
      "bessel",
      "readout"
    ],
    "repoKeywords": [
      "mace",
      "equiformerv2",
      "nequip",
      "schnet",
      "allegro"
    ],
    "stages": [
      {
        "id": "mol_rad",
        "label": "Atomic Z Embedding, Spherical Harmonics & Bessel Radial Basis (e3nn)",
        "badge": "BESSEL + Y_LM IRREP",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[|E|, D_rad], Y_{lm}(r_hat)",
        "formula": "e_{ij} = BesselRBF(||r_{ij}||) * SmoothCutoff; Y_{lm} = SphericalHarmonics(r_ij / ||r_ij||)",
        "summary": "Decomposes 3D atomic displacement vectors strictly into radial Bessel distance envelopes and O(3)-equivariant spherical harmonic irreps Y_{lm}.",
        "subModules": [
          "Atomic Number Z_i Emb",
          "Smooth Bessel Cutoff",
          "Spherical Harmonic Y_lm"
        ],
        "tensorPatterns": [
          "node_embedding",
          "radial_embedding",
          "spherical_harmonics"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "width D_enc"
      },
      {
        "id": "mol_tp",
        "label": "Symmetric Tensor Product Clebsch-Gordan Couplings (MACE / NequIP)",
        "badge": "CLEBSCH-GORDAN TP",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[|V|, N_irreps]",
        "formula": "m_i^{(l)} = Sum_{l1, l2} CG(l1, l2 -> l) * (h_j^{(l1)} (x) Y^{(l2)}(r_hat)) * MLP(RBF)",
        "summary": "Couples neighbor features and spatial harmonics rigorously via Clebsch-Gordan coefficients so every hidden feature transforms strictly as O(3) scalars/vectors/tensors.",
        "subModules": [
          "l1 x l2 -> l Tensor Prod",
          "Multi-Body Symmetric Basis",
          "Gate Equivariant NonLin"
        ],
        "tensorPatterns": [
          "interactions",
          "products"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_interactions",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "mol_rad"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "mol_norm",
        "label": "Many-Body Equivariant Potential Residual & Layer Coupling",
        "badge": "MANY-BODY ENERGY",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[|V|, N_scalars]",
        "formula": "E_i = LinearReadout(Invariant_l0(m_i)) + HigherBodySkip(h_i)",
        "summary": "Aggregates invariant l=0 scalar channels cleanly across atomic environments into smooth potential energy contributions.",
        "subModules": [
          "Equivariant Skip Gate",
          "Invariant l=0 Gather",
          "Periodic Boundary PBC"
        ],
        "tensorPatterns": [
          "readouts"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "mol_tp"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "mol_ef",
        "label": "Total Potential Energy E & Exact Autodiff Atomic Forces -nabla E Head",
        "badge": "ENERGY + FORCES",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, 1] + [|V|, 3]",
        "formula": "E = Sum_i E_i; F_i = -dE/dR_i; Stress = (1/V) dE/d_strain",
        "summary": "Evaluates DFT-level molecular energies and derives strictly curl-free conservative 3D forces F_i = -grad E for microsecond MD simulations.",
        "subModules": [
          "Total Energy Summation",
          "Conservative Force -grad E",
          "Virial Stress Tensor"
        ],
        "tensorPatterns": [
          "readouts",
          "energy"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mol_norm"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "bio_omics.molecular_generation",
    "domainFamily": "bio_omics",
    "title": "Valence-Valid 3D/Graph Molecular Generator (EDM / GeoDiff / JT-VAE)",
    "priority": "P5",
    "status": "declarative_preview",
    "generativeParadigms": [
      "generative.diffusion_score",
      "generative.vae"
    ],
    "modelTypes": [
      "jt_vae",
      "edm_mol",
      "geodiff",
      "graphaf"
    ],
    "architectures": [
      "EDM3DMoleculeModel",
      "JTVAEModel",
      "GeoDiffModel"
    ],
    "tensorPatterns": [
      "egnn",
      "junction_tree",
      "conformer",
      "bond_pred"
    ],
    "repoKeywords": [
      "edm",
      "geodiff",
      "jt-vae",
      "molecule-generation"
    ],
    "stages": [
      {
        "id": "mgen_in",
        "label": "Noisy 3D Atom Types + Continuous Spatial Coords (EDM / GeoLDM)",
        "badge": "3D ATOM + XYZ NOISE",
        "opKind": "spatial",
        "componentKind": "spatial_3d",
        "shapeExpr": "[B, N_atoms, 3+K_elem]",
        "formula": "(x_t, h_t) = CoM_Free_GaussianNoise(x_0, h_0, t) [Zero Center-of-Mass Subspace]",
        "summary": "Samples noise strictly inside the zero-Center-of-Mass subspace to guarantee strict E(3) translation invariance for 3D molecular generation.",
        "subModules": [
          "Zero-CoM Subspace",
          "One-Hot / Charge H_t",
          "Gaussian Coord X_t"
        ],
        "tensorPatterns": [
          "embedding"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "width D_enc"
      },
      {
        "id": "mgen_time",
        "label": "Continuous Molecular Diffusion Schedule (SNR & Alpha/Sigma)",
        "badge": "EDM SNR SCHEDULE",
        "opKind": "embed",
        "componentKind": "timestep_schedule",
        "shapeExpr": "[B, D_t]",
        "formula": "t_emb = NoiseScheduleMLP(t) [Separate Coord vs Atom Type SNR]",
        "summary": "Coordinates joint smoothing of continuous atomic bond lengths with categorical element identities across denoising noise levels.",
        "subModules": [
          "Polynomial Noise Sched",
          "SNR Timestep Emb",
          "Conditioning Pocket Ctx"
        ],
        "tensorPatterns": [
          "time_embed"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "mgen_den",
        "label": "E(3)-Equivariant Graph Coordinate + Feature Denoiser (EGNN)",
        "badge": "EGNN 3D DENOISER",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, N_atoms, 3+D]",
        "formula": "eps_x, eps_h = EGNN_Layers(x_t, h_t, t_emb, pocket_ctx) - MeanCoM(eps_x)",
        "summary": "Predicts equivariant 3D coordinate denoising vectors and invariant atom-type updates while subtracting Center-of-Mass drift at every layer.",
        "subModules": [
          "Pairwise Distance Message",
          "Equiv Coord Update dx",
          "CoM Drift Subtract"
        ],
        "tensorPatterns": [
          "egnn\\.layers",
          "dynamics"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "n_layers",
        "defaultRepeatCount": 9,
        "edgesFrom": [
          "mgen_in",
          "mgen_time"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "mgen_out",
        "label": "Valid Valency Bond Inference & 3D Ligand/Pocket Output Head",
        "badge": "3D LIGAND CONFORMER",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_atoms, 3+K]",
        "formula": "Mol_3D = ReconstructBonds(x_0, h_0; OpenBabel / RDKit)",
        "summary": "Emits chemically valid 3D ligand geometries or de novo drug pockets matching target receptor steric complementarity.",
        "subModules": [
          "Final Atom Discretize",
          "3D Valence Bond Lookup",
          "SDF / Conformer Export"
        ],
        "tensorPatterns": [
          "out_layer"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mgen_den"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "bio_omics.rna_sequence_structure_model",
    "domainFamily": "bio_omics",
    "title": "Secondary Structure & Base-Pair RNA LM (RNA-FM / RNA-BERT)",
    "priority": "P5",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_token_prediction"
    ],
    "modelTypes": [
      "rna_fm",
      "rna_bert"
    ],
    "architectures": [
      "RNAFMModel",
      "RNABertModel"
    ],
    "tensorPatterns": [
      "rna_embeddings",
      "secondary_struct",
      "pairing_head"
    ],
    "repoKeywords": [
      "rna-fm",
      "rna-bert",
      "rna-folding"
    ],
    "stages": [
      {
        "id": "rna_in",
        "label": "Nucleotide Base (A,U,C,G) Token & Dot-Bracket Secondary Context",
        "badge": "RNA NUCLEOTIDES",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, L_nt, D]",
        "formula": "H_0 = BaseEmbed(A,U,C,G) + RelPos(i)",
        "summary": "Tokenizes RNA strands alongside optional secondary pseudoknot/dot-bracket clues.",
        "subModules": [
          "A/U/C/G Token Table",
          "RNA Rotary Pos",
          "Pair Matrix Init z_{ij}"
        ],
        "tensorPatterns": [
          "embeddings"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "rna_tr",
        "label": "Evolutionary Bidirectional RNA Language Backbone (RNA-FM / RiNALMo)",
        "badge": "RNA-FM BACKBONE",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, L_nt, D]",
        "formula": "H_L = BidirTransformer_L(H_0)",
        "summary": "Learns Watson-Crick + wobble G-U base-pairing constraints, hairpins, and evolutionary tertiary folds across non-coding RNAs.",
        "subModules": [
          "RNA Rotary MHSA",
          "SwiGLU Stem-Loop MLP",
          "Context Norm"
        ],
        "tensorPatterns": [
          "encoder\\.layers",
          "transformer"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_hidden_layers",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "rna_in"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "rna_sym",
        "label": "Symmetric Outer-Product Base-Pair Coupling & Triangle Contact Refiner",
        "badge": "OUTER-PROD BASE-PAIR",
        "opKind": "field",
        "componentKind": "scientific_field",
        "shapeExpr": "[B, L_nt, L_nt, D_p]",
        "formula": "Z_{ij} = Sym(MLP_pair([H_i * H_j, |H_i - H_j|])) -> ResNet2D_or_Tri(Z)",
        "summary": "Constructs symmetric pairwise base-pair tensors enforcing non-overlapping base-pairing constraints across stem loops and pseudoknots.",
        "subModules": [
          "Symmetric Outer Product",
          "2D Conv / Triangle Clean",
          "Pseudoknot Consistency"
        ],
        "tensorPatterns": [
          "pair_head",
          "resnet_2d"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "rna_tr"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "rna_pair",
        "label": "2D Base-Pair Contact Map & 3D RNA Coordinate Folding Head",
        "badge": "2D PAIR / 3D FOLD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, L_nt, L_nt]",
        "formula": "P_{ij} = Sigmoid(SymLinear(Z_{ij})) -> SecondaryStruct & Torsion3D",
        "summary": "Outputs symmetric binary secondary base-pairing probability matrices, translation efficiency, or 3D RNA coordinates.",
        "subModules": [
          "Symmetrized Pair Logit",
          "Hungarian/Post-Constraint",
          "3D Torsion / Fold"
        ],
        "tensorPatterns": [
          "contact_head",
          "sec_struct_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "rna_sym"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "bio_omics.spatial_omics_model",
    "domainFamily": "bio_omics",
    "title": "Spatial Tissue Transcriptomics GNN-Transformer (STAGATE / CellCharter)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.node_classification"
    ],
    "modelTypes": [
      "spatial_omics",
      "stagate",
      "cellcharter"
    ],
    "architectures": [
      "STAGATEModel",
      "SpatialOmicsModel"
    ],
    "tensorPatterns": [
      "spatial_adj",
      "cell_type_adj",
      "gat_conv"
    ],
    "repoKeywords": [
      "stagate",
      "spatial-transcriptomics",
      "visium",
      "cellcharter"
    ],
    "stages": [
      {
        "id": "so_vis",
        "label": "H&E Histopathology Patch Vision Tile Encoder + Spot Coords",
        "badge": "H&E HISTOLOGY VIT",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[N_spots, D_vis]",
        "formula": "V_s = PathViT(CropTile_224(Slide, x_s, y_s))",
        "summary": "Extracts fine cellular morphology (nuclei, glands, fibrosis) around every Visium/Xenium spatial transcriptomics capture spot.",
        "subModules": [
          "Histology 224px Crop",
          "Cell Morphology ViT",
          "Spatial Micro-Env"
        ],
        "tensorPatterns": [
          "vision_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "so_in",
        "label": "Spot Gene Expression Vector + Tissue Niche Encoder",
        "badge": "SPOT EXPRESSION",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[N_spots, D_exp]",
        "formula": "G_s = ExpressionMLP(Log1p(RNA_spot_s)) + SpatialCoord(x_s, y_s)",
        "summary": "Encodes spot/cell mRNA counts paired with tissue slice micron XY spatial geometry.",
        "subModules": [
          "Log1p Gene Vector",
          "Spatial Tissue Coords",
          "Feature Norm"
        ],
        "tensorPatterns": [
          "expr_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "so_gat",
        "label": "Spatial Neighborhood Graph Attention Across Adjacent Tissue Niches",
        "badge": "TISSUE NICHE GAT",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[N_spots, D]",
        "formula": "H_s = SpatialGAT([V_s ; G_s], Adjacency = Delaunay_or_Radius(x, y))",
        "summary": "Passes cell-cell micro-environment signaling across neighboring tissue spots via graph attention weighted by physical micron distances.",
        "subModules": [
          "Delaunay Tissue Graph",
          "Distance-Biased GAT",
          "Vis-Gene Multimodal Fuse"
        ],
        "tensorPatterns": [
          "gat_layers",
          "spatial_gnn"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "so_vis",
          "so_in"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "so_out",
        "label": "Tissue Domain Clustering & Histology -> Spatial Gene Imputation Head",
        "badge": "DOMAIN / GENE IMPUTE",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[N_spots, G_genes]",
        "formula": "Domain, GeneImpute = DomainHead(H_s), ExprHead(H_s)",
        "summary": "Segments tumor microenvironments, predicts gene expression from cheap H&E stains alone, and identifies spatially variable pathways.",
        "subModules": [
          "Niche Domain Logits",
          "H&E->Gene Expression",
          "Microenvironment Score"
        ],
        "tensorPatterns": [
          "domain_head",
          "gene_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "so_gat"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "bio_omics.multi_omics_fusion",
    "domainFamily": "bio_omics",
    "title": "Paired Assay Cross-Modal Multi-Omics Transformer (MOFA / Multi-Omics)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.survival_hazard"
    ],
    "modelTypes": [
      "multi_omics_transformer",
      "mofa_net"
    ],
    "architectures": [
      "MultiOmicsTransformerModel",
      "MOFANetModel"
    ],
    "tensorPatterns": [
      "rna_enc",
      "atac_enc",
      "prot_enc",
      "omics_fusion"
    ],
    "repoKeywords": [
      "multi-omics",
      "citeseq",
      "multiome"
    ],
    "stages": [
      {
        "id": "mo_rna",
        "label": "Modality 1: scRNA-Seq Transcriptome Encoder Branch",
        "badge": "SCRNA ENCODER",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[B, D_rna]",
        "formula": "Z_rna = ModalityEncoder_RNA(NormCounts_RNA)",
        "summary": "Encodes gene expression matrices across thousands of mRNA transcripts with modality-specific sparsity normalization.",
        "subModules": [
          "LogNorm RNA Input",
          "Dropout + Residual MLP",
          "RNA Latent Proj"
        ],
        "tensorPatterns": [
          "rna_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "mo_atac",
        "label": "Modality 2: scATAC-Seq Chromatin / Surface Protein CITE-Seq Branch",
        "badge": "ATAC / CITE ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, D_atac]",
        "formula": "Z_atac = ModalityEncoder_ATAC(TF_IDF(Peaks_Chromatin))",
        "summary": "Encodes chromatin accessibility peaks or surface protein ADT counts with TF-IDF scaling into a shared aligned width.",
        "subModules": [
          "Chromatin Peak Stem",
          "TF-IDF / CLR Scale",
          "Epigenetic Attn Stack"
        ],
        "tensorPatterns": [
          "atac_encoder",
          "protein_encoder"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 2,
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "mo_fuse",
        "label": "Cross-Modal Mixture-of-Experts / Product-of-Experts Joint Latent VAE",
        "badge": "MOE / POE LATENT",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[B, D_joint]",
        "formula": "q(z | x_rna, x_atac) = PoE(q_rna, q_atac) [handles missing modalities]",
        "summary": "Combines available omics modalities cleanly via Product/Mixture-of-Experts variational distributions so even unpaired single-modality cells project accurately.",
        "subModules": [
          "Cross-Modal PoE Merge",
          "Reparameterized Joint Z",
          "Missing-Modal Robust"
        ],
        "tensorPatterns": [
          "joint_vae",
          "fusion"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mo_rna",
          "mo_atac"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "mo_head",
        "label": "Cross-Modality Translation & Modality-Specific Negative Binomial Decoders",
        "badge": "CROSS-OMIC DECODER",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, G_rna+P_atac]",
        "formula": "RNA_hat, ATAC_hat = ZINB_Dec(z), Bernoulli_Dec(z)",
        "summary": "Translates RNA expression into predicted chromatin peaks (and vice versa) alongside joint multi-omic cell lineage trajectories.",
        "subModules": [
          "ZINB RNA Counts Dec",
          "Bernoulli Peak Recon",
          "Cross-Omic Imputation"
        ],
        "tensorPatterns": [
          "rna_decoder",
          "atac_decoder"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mo_fuse"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "bio_omics.gene_regulatory_graph",
    "domainFamily": "bio_omics",
    "title": "Directed TF-Target Gene Regulatory GNN (GRN-GNN / DeepSEM)",
    "priority": "P5",
    "status": "declarative_preview",
    "taskHeads": [
      "head.link_prediction",
      "head.node_classification"
    ],
    "modelTypes": [
      "grn_gnn",
      "deepsem"
    ],
    "architectures": [
      "GRNGNNModel",
      "DeepSEMModel"
    ],
    "tensorPatterns": [
      "adj_A",
      "grn_enc",
      "grn_dec"
    ],
    "repoKeywords": [
      "deepsem",
      "grn",
      "gene-regulatory"
    ],
    "stages": [
      {
        "id": "grn_in",
        "label": "Directed TF -> Target Regulatory Prior Graph + Perturbed Expression State",
        "badge": "TF->GENE GRAPH",
        "opKind": "embed",
        "componentKind": "token_embed",
        "shapeExpr": "[N_genes, D]",
        "formula": "H_0, E_prior = ExprEmbed(gene_x) + TF_RoleEmb, KnownBindingAdjacency",
        "summary": "Initializes transcription-factor (TF) vs target gene node embeddings over biological motif/ChIP-seq candidate edges.",
        "subModules": [
          "TF vs Target Node Emb",
          "Chromatin Motif Prior",
          "Perturb Mask Flag"
        ],
        "tensorPatterns": [
          "gene_embed",
          "prior_graph"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "input -> D_enc"
      },
      {
        "id": "grn_mp",
        "label": "Causal / Directed Regulatory Graph Message Passing (GEARS / DeepSEM)",
        "badge": "REGULATORY MPNN",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[N_genes, D]",
        "formula": "m_g = Sum_{tf in Reg(g)} W_dir(h_tf, alpha_{tf->g}) [Directed Causal Graph]",
        "summary": "Propagates genetic CRISPR knockdown/overexpression shockwaves downstream across co-expression and GO-similarity directed edges.",
        "subModules": [
          "Directed TF Signal Prop",
          "Co-Expression + GO Graph",
          "Non-Linear Activation"
        ],
        "tensorPatterns": [
          "gnn_co",
          "gnn_pert"
        ],
        "previewKind": "causal",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "grn_in"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "grn_vae",
        "label": "Structural Causal Model (SCM) & Linear SEM Adjacency Regularization",
        "badge": "SCM / DAG LATENT",
        "opKind": "latent",
        "componentKind": "vae_encoder",
        "shapeExpr": "[N_genes, D_z]",
        "formula": "z = (I - A_dag^T)^{-1} * eps [Acyclic Structural Equation Latent]",
        "summary": "Enforces structural equation causal consistency (DAG acyclicity constraint) over inferred gene-to-gene influence matrix A.",
        "subModules": [
          "Directed SEM Solve",
          "Acyclicity Tr(e^{A o A})",
          "Perturb State Reparam"
        ],
        "tensorPatterns": [
          "sem_enc",
          "adj_A"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "grn_mp"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "grn_out",
        "label": "Post-Perturbation Transcriptome Delta & Directed Edge Graph Head",
        "badge": "PERTURB / DAG OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_genes] + [N_g, N_g]",
        "formula": "Expr_post = Expr_ctrl + Decoder(H_genes, z); GRN = Learned(A_dag)",
        "summary": "Predicts unseen combinatorial CRISPR perturbation expression outcomes and exports inferred directed TF regulatory networks.",
        "subModules": [
          "Post-Perturb Gene Delta",
          "Uncertain Edge Scores",
          "Combinatorial Synergy"
        ],
        "tensorPatterns": [
          "decoder",
          "pred_head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "grn_vae"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  }
] as SubfamilyCatalogEntry[]
