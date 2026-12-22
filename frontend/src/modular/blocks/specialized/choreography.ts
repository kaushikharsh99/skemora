import type { SubStepBlueprint } from '../../primitives/blueprintTypes'
import type { BlockFlowStageInput, BlockNarrationContext, BlockStageNarration } from '../types'
import type { SpecializedBlueprintKind, SpecializedDetectedSpec } from './detect'

export const SPECIALIZED_BLUEPRINTS: Record<SpecializedBlueprintKind, SubStepBlueprint[]> = {
  graph_mp: [
    {
      suffix: 'graph_msg',
      title: node => `${node.label}: Edge Message Construction`,
      headline: () => 'Compute pairwise messages m_{j->i} along connected graph edges',
      body: () => [
        'Every directed or undirected edge (j -> i) combines source node features h_j, destination node features h_i, and edge attributes e_ij (e.g., bond type or distance).',
      ],
      legend: [
        { role: 'adapter', text: 'Pink glowing message packets flowing across graph edges.' },
        { role: 'act', text: 'Cyan node states updated by neighborhood connectivity.' },
      ],
      analogy: 'Like neighbors passing status notes across streets connected on a city map.',
      formula: () => 'm_{j->i}^(l) = MLP_msg(h_i^(l), h_j^(l), e_{ij})',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'graph_mp',
      tensorPatterns: ['edge', 'msg', 'conv'],
    },
    {
      suffix: 'graph_agg',
      title: node => `${node.label}: Permutation-Invariant Aggregation & Update`,
      headline: () => 'Aggregate incoming edge messages and update every node vector',
      body: node => [
        `${node.summary}`,
        'Sum, mean, max, or attention-weighted aggregation guarantees order invariance regardless of node numbering, followed by a GRU/MLP residual node update.',
      ],
      legend: [{ role: 'agg', text: 'Amber aggregated neighborhood summary feeding node update.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'residual',
      visualKind: 'graph_mp',
      isCascade: true,
      layerWords: ['GNN Hop', 'GNN Hop'],
      tensorPatterns: ['mpnn', 'gat', 'gcn', 'layers'],
    },
    {
      suffix: 'graph_norm',
      title: node => `${node.label}: Residual Node State & GraphNorm`,
      headline: () => 'Stabilize over-smoothing across multi-hop message passing layers',
      body: () => [
        'Skip residuals and GraphNorm/LayerNorm rescale node embeddings per graph instance so multi-hop propagation preserves distinct structural node roles.',
      ],
      legend: [{ role: 'agg', text: 'Amber normalized node representation across graph topology.' }],
      formula: () => 'h_i^(l+1) = GraphNorm(h_i^(l) + MLP_upd(h_i^(l), m_i^(l)))',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'norm',
      visualKind: 'norm',
      tensorPatterns: ['norm', 'skip', 'residual'],
    },
  ],
  tabular_tree: [
    {
      suffix: 'tree_split',
      title: node => `${node.label}: Feature Threshold Split Routing`,
      headline: () => 'Route tabular row down threshold comparisons (f_j <= tau)',
      body: () => [
        'Unlike continuous dot products, tree learners compare individual column values against learned split thresholds at internal nodes, routing each row left or right.',
      ],
      legend: [{ role: 'agg', text: 'Amber highlighted decision path traversing tree thresholds.' }],
      analogy: 'Like following a crisp clinical diagnostic flowchart yes/no question by question.',
      formula: () => 'node_next = x[j] <= tau ? left_child : right_child',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'moe',
      visualKind: 'tree_ensemble',
      tensorPatterns: ['trees', 'feature_importances'],
    },
    {
      suffix: 'tree_gain',
      title: node => `${node.label}: Oblivious / Orthogonal Split Selection & Margin`,
      headline: () => 'Evaluate information gain / entmax soft-routing across ensemble splits',
      body: () => [
        'Gradient-boosted trees select threshold partitions minimizing second-order Hessian loss, while differentiable NODE trees compute smooth entmax leaf mixtures.',
      ],
      legend: [{ role: 'adapter', text: 'Highlighted split branch probabilities across decision depth.' }],
      formula: () => 'score_split = Entmax_or_Gain(f_j - tau, log_scale)',
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'moe',
      visualKind: 'tree_ensemble',
      tensorPatterns: ['thresholds', 'log_temperatures'],
    },
    {
      suffix: 'tree_leaf',
      title: node => `${node.label}: Ensemble Leaf Residual Accumulation`,
      headline: () => 'Sum weighted leaf predictions across trees in the ensemble',
      body: node => [
        `${node.summary}`,
        'Bagged forests average leaf probabilities across parallel trees, while gradient-boosted ensembles add scaled leaf residuals eta * f_k(x) sequentially.',
      ],
      legend: [{ role: 'weight', text: 'Ensemble leaf weights aggregated across K estimators.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'output',
      animKind: 'residual',
      visualKind: 'tree_ensemble',
      isCascade: true,
      layerWords: ['Tree', 'Tree'],
    },
  ],
  tabular_attn: [
    {
      suffix: 'tab_embed',
      title: node => `${node.label}: Numerical + Categorical Feature Tokenization`,
      headline: () => 'Turn every spreadsheet column into its own embedding token',
      body: () => [
        'Scalar numbers pass through periodic/linear feature tokenizers (W_j * x_j + b_j) while categorical columns look up learned table rows, aligning all columns into width D.',
      ],
      legend: [{ role: 'io', text: 'One token vector created per tabular column/feature.' }],
      formula: () => 'T_j = FeatureEmbed_j(x_j) in R^{B x 1 x D}',
      shape: node => node.shapeStr,
      role: 'tokenizer',
      animKind: 'embed',
      visualKind: 'embed',
    },
    {
      suffix: 'tab_attn',
      title: node => `${node.label}: Feature / Context-Row Attention`,
      headline: () => 'Capture cross-column interactions (and in-context support rows)',
      body: node => [
        `${node.summary}`,
        'Bidirectional self-attention across feature columns (and support-example rows in TabPFN-style ICL) models complex non-linear feature interactions.',
      ],
      legend: [{ role: 'weight', text: 'Feature-to-feature attention matrix across table columns.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'softmax',
      previewKind: 'bidirectional',
      isCascade: true,
      layerWords: ['Table Layer', 'Table Layer'],
    },
    {
      suffix: 'tab_residual',
      title: node => `${node.label}: Tabular Feature FFN & Column Residual Refinement`,
      headline: () => 'Refine attended column representations with non-linear tabular MLP',
      body: () => [
        'GEGLU or ReGLU point-wise MLPs refine mixed column representations per row while residual connections preserve raw calibrated feature magnitudes.',
      ],
      legend: [{ role: 'act', text: 'Cyan refined tabular feature embeddings per row.' }],
      formula: () => 'T_out = T_attn + FFN_GEGLU(LayerNorm(T_attn))',
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'residual',
      visualKind: 'residual',
    },
  ],
  world_dynamics: [
    {
      suffix: 'world_obs',
      title: node => `${node.label}: Latent World State Representation`,
      headline: () => 'Encode sensor observations into compact predictive latent state z_t',
      body: () => [
        'Visual or sensory inputs encode into latent state z_t (or discrete stochastic tokens) discarding unpredictable pixel clutter while retaining physics and geometry.',
      ],
      legend: [{ role: 'vision', text: 'Purple world state encoding summarizing current environment state.' }],
      formula: () => 'z_t = Enc_obs(o_t)',
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'world_rollout',
    },
    {
      suffix: 'world_stoch',
      title: node => `${node.label}: Stochastic Prior vs Posterior Dynamics Matching`,
      headline: () => 'Sample uncertain environment transitions via discrete/Gaussian latents',
      body: () => [
        'RSSM/Dreamer and token world models match stochastic prior transition p(z_t | h_t) against observation posterior q(z_t | h_t, o_t) via KL balancing.',
      ],
      legend: [{ role: 'adapter', text: 'Stochastic latent state transition distribution matching real observations.' }],
      formula: () => 'z_t ~ p_theta(z_t | h_t) with KL(q(z_t | h_t, x_t) || p(z_t | h_t))',
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'rope',
      visualKind: 'vae_reparam',
    },
    {
      suffix: 'world_rollout',
      title: node => `${node.label}: Action-Conditioned Dynamics Imagination`,
      headline: () => 'Roll out latent state z_t -> z_{t+1} -> ... -> z_{t+H} under actions',
      body: node => [
        `${node.summary}`,
        'Conditioned on candidate action a_t, the recurrent/transformer dynamics transition predicts future states z_{t+k} inside latent space without rendering pixels at every step.',
      ],
      legend: [{ role: 'act', text: 'Cyan imagined trajectory of latent states across horizon H.' }],
      analogy: 'Like mentally simulating several chess moves ahead in your head before moving a piece.',
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'rope',
      visualKind: 'world_rollout',
      isCascade: true,
      layerWords: ['Rollout Step', 'Rollout Step'],
    },
  ],
  action_policy: [
    {
      suffix: 'act_cond',
      title: node => `${node.label}: Multimodal Observation + Proprioception Conditioning`,
      headline: () => 'Combine camera features, language goal, and robot joint state',
      body: () => [
        'Multi-view camera tokens, optional instruction embeddings, and robot joint/end-effector proprioception q_t are fused into a policy conditioning vector.',
      ],
      legend: [{ role: 'adapter', text: 'Pink fused sensory + instruction conditioning vector.' }],
      formula: () => 'c_policy = Concat(Z_vis, Z_lang, Embed(q_proprio))',
      shape: node => node.shapeStr,
      role: 'adapter',
      animKind: 'merger',
      visualKind: 'adaln_mod',
    },
    {
      suffix: 'act_refine',
      title: node => `${node.label}: Temporal Policy Flow / Noise Refinement`,
      headline: () => 'Denoise continuous multimodal action distribution over K horizon steps',
      body: () => [
        'Action expert blocks iteratively denoise Gaussian noise toward kinematically smooth multi-DOF joint trajectories under AdaLN conditioning.',
      ],
      legend: [{ role: 'agg', text: 'Amber action trajectory iteratively converging across denoising steps.' }],
      formula: () => 'a_{t-dt} = a_t - dt * v_theta(a_t, t, c_policy)',
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'residual',
      visualKind: 'denoising_loop',
    },
    {
      suffix: 'act_chunk',
      title: node => `${node.label}: Action Chunk Horizon Synthesis`,
      headline: () => 'Generate K future robot control waypoints as a smooth trajectory chunk',
      body: node => [
        `${node.summary}`,
        'Rather than predicting 1 noisy motor command at a time, predicting an action chunk a_{t:t+K} (via Diffusion, Flow Matching, or ACT) yields smooth temporally coherent robot motion.',
      ],
      legend: [{ role: 'io', text: 'Predicted K-step action chunk [B, K_horizon, D_act].' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'output',
      animKind: 'residual',
      visualKind: 'world_rollout',
    },
  ],
  spatial_3d: [
    {
      suffix: 'sp3d_encode',
      title: node => `${node.label}: 3D Geometric / Voxel / Splat Field Encoding`,
      headline: () => 'Organize 3D coordinates, voxels, or Gaussians in metric space',
      body: () => [
        'Sparse 3D points, camera rays, or voxel features are encoded with positional harmonics or sparse 3D convolutions while preserving metric XYZ topology.',
      ],
      legend: [{ role: 'vision', text: 'Purple 3D geometric field primitives (points, voxels, or Gaussians).' }],
      formula: () => 'F_3D = SparseSpatialEncoder(X_xyz, feat_in)',
      shape: node => node.shapeStr,
      role: 'vision',
      animKind: 'patchify',
      visualKind: 'spatial_3d',
    },
    {
      suffix: 'sp3d_attributes',
      title: node => `${node.label}: Anisotropic 3D Covariance & Spherical Harmonics`,
      headline: () => 'Parameterize metric 3D scales, rotations, opacity, and view color',
      body: () => [
        'Predicted 3D primitives decode position XYZ, quaternion rotation, anisotropic 3-axis scales (Covariance = R S S^T R^T), alpha opacity, and view-dependent Spherical Harmonics.',
      ],
      legend: [{ role: 'weight', text: 'Blue 3D geometric attribute heads (XYZ, Scale, Quat, SH Color).' }],
      formula: () => 'Sigma = R * S * S^T * R^T, Color = sum_{l,m} sh_{lm} * Y_{lm}(ray)',
      shape: node => node.shapeStr,
      role: 'weights',
      animKind: 'merger',
      visualKind: 'spatial_3d',
    },
    {
      suffix: 'sp3d_render',
      title: node => `${node.label}: Differentiable Volumetric / Splat Projection`,
      headline: () => 'Integrate or rasterize 3D primitives into views or 3D predictions',
      body: node => [
        `${node.summary}`,
        'Alpha-blended ray marching or differentiable 3D Gaussian splatting projects 3D scene parameters onto target camera rays cleanly.',
      ],
      legend: [{ role: 'act', text: 'Cyan rendered projections / 3D geometric attributes.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'output',
      animKind: 'merger',
      visualKind: 'spatial_3d',
      isCascade: true,
      layerWords: ['3D Stage', '3D Stage'],
    },
  ],
  scientific_field: [
    {
      suffix: 'sci_input',
      title: node => `${node.label}: Physical / Biological Coordinate & Spectral Lift`,
      headline: () => 'Encode physical coordinates, residues, or spectral modes into tensor space',
      body: () => [
        'Continuous PDE coordinates, molecular 3D frames, MSA alignments, or quantum circuit parameters lift into structured equivariant/spectral latent representations.',
      ],
      legend: [{ role: 'vision', text: 'Spectral / equivariant input field tensor.' }],
      formula: () => 'u_0 = SpectralOrEquivariantLift(X_phys)',
      shape: node => node.shapeStr,
      role: 'input',
      animKind: 'patchify',
      visualKind: 'graph_mp',
    },
    {
      suffix: 'sci_operator',
      title: node => `${node.label}: Domain Operator / Pairformer Evolution`,
      headline: () => 'Evolve physical fields or pairwise geometric couplings across layers',
      body: node => [
        `${node.summary}`,
        'Equivariant message updates, Fourier spectral multiplications, or triangle multiplicative updates enforce physical conservation and symmetry constraints.',
      ],
      legend: [{ role: 'agg', text: 'Amber field operator updating coupled scientific states.' }],
      formula: node => node.formula,
      shape: node => node.shapeStr,
      role: 'activation',
      animKind: 'softmax',
      visualKind: 'graph_mp',
      isCascade: true,
      layerWords: ['Operator Block', 'Operator Block'],
    },
    {
      suffix: 'sci_conserve',
      title: node => `${node.label}: Physical Symmetry & Flux Residual Check`,
      headline: () => 'Preserve physical conservation, equivariance, and boundary consistency',
      body: () => [
        'Operator residuals preserve divergence/energy bounds or SE(3) rotation/translation equivariance before advancing the continuous-time physical rollout.',
      ],
      legend: [{ role: 'act', text: 'Cyan physically consistent field update respecting domain invariants.' }],
      formula: () => 'u_{l+1} = sigma(W * u_l + K_op(u_l)) + ConserveResidual(u_l)',
      shape: node => node.shapeStr,
      role: 'aggregate',
      animKind: 'residual',
      visualKind: 'residual',
    },
  ],
}

export function narrateSpecializedStage(
  detected: SpecializedDetectedSpec,
  stage: BlockFlowStageInput,
  _ctx: BlockNarrationContext,
): BlockStageNarration | null {
  const idLower = stage.id.toLowerCase()
  const titleLower = stage.title.toLowerCase()
  if (
    !/graph|tree|tab|world|action|chunk|sp3d|triplane|sci|pairformer|fourier|fft|band|quantil/.test(
      idLower + ' ' + titleLower,
    )
  ) {
    return null
  }
  if (stage.richMeta) {
    return {
      chapter: stage.richMeta.chapter,
      headline: stage.richMeta.headline,
      body: stage.richMeta.body,
      legend: stage.richMeta.legend,
      analogy: stage.richMeta.analogy,
    }
  }
  return {
    chapter: `${detected.domainFamily.replace(/_/g, ' ').toUpperCase()} Operator`,
    headline: 'Apply domain-specific structural inductive biases across specialized tensors',
    body: [
      stage.subtitle ||
        'Domain-specialized operators preserve geometric equivariance, graph topology, decision thresholds, or temporal rollout consistency.',
    ],
    legend: [
      { role: 'agg', text: 'Amber domain-specific structural operator or threshold metric.' },
      { role: 'act', text: 'Cyan transformed domain state tensor.' },
    ],
  }
}
