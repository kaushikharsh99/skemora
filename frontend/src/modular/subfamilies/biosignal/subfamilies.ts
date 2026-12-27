import type { SubfamilyCatalogEntry } from '../../../engine/domains/types'

export const SUBFAMILIES = [
  {
    "id": "biosignal.ecg_encoder",
    "domainFamily": "biosignal",
    "title": "12-Lead Cardiac ECG Masked/ResNet Encoder (ECG-FM)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.masked_reconstruction",
      "objective.contrastive_alignment"
    ],
    "taskHeads": [
      "head.sequence_classification",
      "head.anomaly_score"
    ],
    "modelTypes": [
      "ecg_fm",
      "ecg_resnet"
    ],
    "architectures": [
      "ECGFMModel",
      "ECGResNet1D"
    ],
    "configKeys": [
      "num_leads",
      "sampling_rate_hz"
    ],
    "tensorPatterns": [
      "lead_conv",
      "wav2vec_ecg",
      "classifier"
    ],
    "pipelineTags": [
      "tabular-classification"
    ],
    "repoKeywords": [
      "ecg-fm",
      "ecg",
      "arrhythmia",
      "12-lead"
    ],
    "stages": [
      {
        "id": "ecg_in",
        "label": "12-Lead Cardiac Filterbank & Morphological Conv1d Tokenizer (P-QRS-T)",
        "badge": "12-LEAD ECG STEM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, T_patch, D]",
        "formula": "Z_0 = MultiScaleConv1d(Lead_12_ECG_500Hz) + LeadPosEmb(I..V6)",
        "summary": "Separates synchronized 12-lead cardiac millivolt traces into multi-scale kernels tuned to sharp QRS spikes and broader P/T wave repolarization.",
        "subModules": [
          "12-Lead ECG Input",
          "Multi-Kernel QRS Conv",
          "Lead Spatial Emb"
        ],
        "tensorPatterns": [
          "patch_embed",
          "conv_stem"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "ecg_res",
        "label": "1D Residual Dilated Beat-Morphology Feature Pyramid",
        "badge": "BEAT MORPHOLOGY CNN",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, C, T_beat]",
        "formula": "F_beat = ResNet1D_SE(Z_0) [Captures ST elevation, QTc, bundle blocks]",
        "summary": "Extracts beat-to-beat cardiac waveform shapes and Squeeze-Excite channel balances across limb and precordial leads.",
        "subModules": [
          "ResNet1D SE Blocks",
          "Local QRS / ST Segment",
          "2x Temporal Strides"
        ],
        "tensorPatterns": [
          "resnet",
          "stages"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "ecg_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "ecg_tr",
        "label": "Rhythm & Beat-Interval Cardiac Transformer Encoder",
        "badge": "RHYTHM TRANSFORMER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, T_beat, D]",
        "formula": "H_ecg = Transformer_L(F_beat) [Models arrhythmias over 10s+ strips]",
        "summary": "Detects irregular R-R interval rhythms, paroxysmal atrial fibrillation, and premature ventricular complexes across full strips.",
        "subModules": [
          "Long-Strip Rhythm Attn",
          "Lead Coupling Context",
          "Cardio Norm"
        ],
        "tensorPatterns": [
          "blocks",
          "encoder"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 6,
        "edgesFrom": [
          "ecg_res"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "ecg_head",
        "label": "Multi-Label Arrhythmia, STEMI & Ejection-Fraction Clinical Head",
        "badge": "CARDIAC DIAG HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_cardio]",
        "formula": "p_diag = Sigmoid(AttentionPool(H_ecg))",
        "summary": "Classifies life-threatening arrhythmias, ST-elevation myocardial infarction, and silent structural heart biomarkers.",
        "subModules": [
          "Rhythm Saliency Pool",
          "Multi-Label Diagnostic",
          "Clinical Thresholds"
        ],
        "tensorPatterns": [
          "classifier",
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "ecg_tr"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "biosignal.eeg_encoder",
    "domainFamily": "biosignal",
    "title": "Spatial-Electrode Brain BCI Transformer (EEGNet / EEG-Conformer / BENDR)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.anomaly_score"
    ],
    "modelTypes": [
      "eegnet",
      "eeg_conformer",
      "bendr",
      "labram"
    ],
    "architectures": [
      "EEGNetModel",
      "EEGConformerModel",
      "BENDRModel",
      "LaBraMModel"
    ],
    "configKeys": [
      "montage",
      "eeg_channels"
    ],
    "tensorPatterns": [
      "spatial_conv",
      "temporal_conv",
      "electrode_pos"
    ],
    "pipelineTags": [
      "audio-classification"
    ],
    "repoKeywords": [
      "eegnet",
      "eeg-conformer",
      "bendr",
      "labram",
      "bci"
    ],
    "stages": [
      {
        "id": "eeg_in",
        "label": "Multi-Channel 10-20 Scalp Electrode Spatial + Spectral Patcher (BIOT/LaBraM)",
        "badge": "10-20 EEG + FFT STEM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, N_chan*T_win, D]",
        "formula": "Z_0 = TemporalConv_plus_FFT(EEG_uV) + ElectrodeCoordEmb(Cz, Fp1, O2)",
        "summary": "Pairs 1-second EEG patches and Delta/Theta/Alpha/Beta/Gamma spectral bands with arbitrary scalp 10-20 electrode spatial encodings.",
        "subModules": [
          "10-20 Channel Coords",
          "Delta..Gamma Spectral",
          "Per-Patch RMS Norm"
        ],
        "tensorPatterns": [
          "patch_embed",
          "pos_embed"
        ],
        "previewKind": "bidirectional",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "eeg_chan",
        "label": "Inter-Electrode Spatial Volume-Conduction Graph / Mixing Step",
        "badge": "SCALP TOPOGRAPHY",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, N_chan, T_win, D]",
        "formula": "H_spat = ScalpSpatialMix(Z_0, InterElectrodeGraph)",
        "summary": "Exchanges functional phase synchronization and hemispherical symmetry cues across neighboring scalp EEG electrodes.",
        "subModules": [
          "Hemispheric Symmetry",
          "Phase-Lock Coupling",
          "Channel Invariant Pool"
        ],
        "tensorPatterns": [
          "spatial_conv"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "eeg_in"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "eeg_tr",
        "label": "Criss-Cross Spatial-Temporal EEG Foundation Transformer (LaBraM/CBraMod)",
        "badge": "EEG TRANS ENCODER",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_tok, D]",
        "formula": "H_eeg = SpatialTemporalTransformer_L(H_spat) [Channel-Independent + Joint]",
        "summary": "Pretrained via Masked Neural Tokenizer codebook prediction across diverse hospital montages and channel counts.",
        "subModules": [
          "Spatial-Temporal MHSA",
          "Vector Quantized Target",
          "Montage-Agnostic Attn"
        ],
        "tensorPatterns": [
          "blocks",
          "transformer"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "depth",
        "defaultRepeatCount": 12,
        "edgesFrom": [
          "eeg_chan"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "eeg_head",
        "label": "Seizure Onset, BCI Motor-Imagery & Sleep/Anomaly Readout Head",
        "badge": "EEG / BCI TASK HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_classes]",
        "formula": "logits = TaskHead(AttentionPool(H_eeg))",
        "summary": "Decodes motor-imagery Brain-Computer Interface intents, epileptic spike seizures, and neurological state classifications.",
        "subModules": [
          "Spindle / Spike Pool",
          "BCI Intent Classifier",
          "Clinical Event Output"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "eeg_tr"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "biosignal.emg_encoder",
    "domainFamily": "biosignal",
    "title": "Surface Myoelectric Gesture & Torque Conv/TCN (EMGNet)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.action_sequence"
    ],
    "modelTypes": [
      "emgnet"
    ],
    "architectures": [
      "EMGNetModel"
    ],
    "tensorPatterns": [
      "emg_conv",
      "tcn",
      "envelope_stem"
    ],
    "pipelineTags": [
      "audio-classification"
    ],
    "repoKeywords": [
      "emgnet",
      "semg",
      "prosthetic"
    ],
    "stages": [
      {
        "id": "emg_in",
        "label": "High-Rate Surface EMG Bandpass & Rectified Envelope/Patch Stem (1-2kHz)",
        "badge": "SEMG BANDPASS STEM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, C_ring, T_win]",
        "formula": "Z_0 = Conv1d_Envelope(Bandpass_20_450Hz(sEMG_Raw)) + ElectrodeRingPos",
        "summary": "Extracts motor unit action potential (MUAP) firing amplitudes and zero-crossing bursts from dense forearm/leg EMG sleeve rings.",
        "subModules": [
          "20-450Hz Motor Unit Band",
          "RMS / Temporal Conv Stem",
          "Forearm Ring Geometry"
        ],
        "tensorPatterns": [
          "stem",
          "conv_in"
        ],
        "previewKind": "causal",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "emg_tcn",
        "label": "Low-Latency Causal Dilated Temporal ConvNet (Sub-10ms Prosthetic Response)",
        "badge": "CAUSAL EMG TCN",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, D, T_win]",
        "formula": "H_t = CausalDilatedConv1d_Pyramid(Z_0) [Zero Future Lookahead]",
        "summary": "Processes streaming muscle contraction bursts strictly causally over sliding ~50ms windows for natural zero-lag prosthetic/XR interaction.",
        "subModules": [
          "Causal Left-Pad Conv",
          "Muscle Synergy Weights",
          "Sub-10ms Streaming"
        ],
        "tensorPatterns": [
          "tcn",
          "blocks"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "emg_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "emg_rnn",
        "label": "Streaming Sequence Hysteresis & Force Smoothness State Filter",
        "badge": "MUSCLE STATE FILTER",
        "opKind": "rnn",
        "componentKind": "linear_rnn",
        "shapeExpr": "[B, T_win, D_h]",
        "formula": "s_t = CausalGRU_or_LSTM(H_t, s_{t-1})",
        "summary": "Filters transient electrode motion artifacts and preserves continuous grip force persistence cleanly across gestures.",
        "subModules": [
          "Motion-Artifact Filter",
          "Continuous Force Carry",
          "Recurrent State Reset"
        ],
        "tensorPatterns": [
          "rnn",
          "gru"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "emg_tcn"
        ],
        "dimExpr": "width D_enc"
      },
      {
        "id": "emg_head",
        "label": "Continuous Joint Finger Angles, Force & Discrete Gesture Head",
        "badge": "MYOELECTRIC CTRL",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_dof]",
        "formula": "Pose_hand, Gesture = LinearRegress(s_t), Softmax(ClsHead(s_t))",
        "summary": "Outputs smooth 20-DoF dexterous hand kinematic trajectories, pinch gestures, or prosthetic myoelectric commands.",
        "subModules": [
          "20-DoF Finger Kinematics",
          "Pinch/Wrist Classifier",
          "Real-Time XR/Bionic Out"
        ],
        "tensorPatterns": [
          "head",
          "regressor"
        ],
        "previewKind": "causal",
        "edgesFrom": [
          "emg_rnn"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "biosignal.multichannel_temporal_fusion",
    "domainFamily": "biosignal",
    "title": "Wearable Multi-Sensor Health Foundation (PPG / EDA / Temp / Resp)",
    "priority": "P6",
    "status": "declarative_preview",
    "trainingObjectives": [
      "objective.contrastive_alignment",
      "objective.masked_reconstruction"
    ],
    "taskHeads": [
      "head.embedding_pooling",
      "head.anomaly_score"
    ],
    "modelTypes": [
      "ppg_foundation",
      "wearable_fusion"
    ],
    "architectures": [
      "WearableHealthFoundationModel",
      "PPGFoundationEncoder"
    ],
    "tensorPatterns": [
      "channel_enc",
      "cross_signal_attn",
      "daily_summary"
    ],
    "pipelineTags": [
      "feature-extraction"
    ],
    "repoKeywords": [
      "wearable-foundation",
      "ppg",
      "smartwatch-ai"
    ],
    "stages": [
      {
        "id": "mctf_ind",
        "label": "Per-Modality Unimodal Stem Encoders (ECG + PPG + EDA + SpO2 + Resp)",
        "badge": "MULTI-SENSOR STEMS",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "{m: [B, T, D_m]}",
        "formula": "Z_m = ModalityEncoder_m(Signal_m, SampleRate_m) for m in Sensors",
        "summary": "Resamples and encodes heterogeneous clinical sensors (500Hz ECG, 64Hz PPG, 4Hz EDA skin conductance) independently onto synced time steps.",
        "subModules": [
          "Per-Sample-Rate Conv",
          "Missing Sensor Dropout",
          "Time Grid Alignment"
        ],
        "tensorPatterns": [
          "modality_encoders"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "mctf_late",
        "label": "Physiological Cross-Sensor Coupling Branch (Heart-Lung-Autonomic)",
        "badge": "AUTONOMIC GRAPH",
        "opKind": "graph_mp",
        "componentKind": "graph_mp",
        "shapeExpr": "[B, N_sensors, T, D]",
        "formula": "H_phys = SensorInteractionGraph(Concat_m Z_m)",
        "summary": "Models physiological coupling laws (pulse transit time between ECG-R & PPG peaks, respiratory sinus arrhythmia).",
        "subModules": [
          "ECG-PPG Pulse Transit",
          "Resp-Cardiac Coupling",
          "Sensor Imputation Mask"
        ],
        "tensorPatterns": [
          "sensor_graph"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "mctf_ind"
        ],
        "dimExpr": "L_layers hops, hidden=D_enc"
      },
      {
        "id": "mctf_fuse",
        "label": "Cross-Modal Missing-Robust Transformer Fusion Encoder",
        "badge": "MULTIMODAL FUSE ATTN",
        "opKind": "cross_attention",
        "componentKind": "cross_attention",
        "shapeExpr": "[B, T_sync, D]",
        "formula": "H_fuse = CrossSensorAttention([Z_1..Z_M], Mask_present)",
        "summary": "Attends cleanly across available biometric modalities—maintaining accurate state tracking even when a wearable sensor disconnects.",
        "subModules": [
          "Present-Sensor Mask",
          "Cross-Channel Temporal Attn",
          "Artifact Weight Downscale"
        ],
        "tensorPatterns": [
          "fusion_transformer"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "mctf_late"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "mctf_head",
        "label": "Physiological Stress, Hypotension, Sepsis & Vitals Forecast Head",
        "badge": "AUTONOMIC ALERT OUT",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_alerts]",
        "formula": "p_alert = TaskHead(Pool(H_fuse))",
        "summary": "Outputs continuous patient stability indices, stress load, and early clinical decompensation alarms.",
        "subModules": [
          "Autonomic Risk Score",
          "Calibrated ICU Alert",
          "Multi-Sensor Summary"
        ],
        "tensorPatterns": [
          "head"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "mctf_fuse"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "biosignal.sleep_stage_sequence",
    "domainFamily": "biosignal",
    "title": "Dual-Scale Epoch CNN + Overnight PSG Sequence Net (DeepSleepNet / U-Sleep)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.token_classification"
    ],
    "modelTypes": [
      "deepsleepnet",
      "usleep"
    ],
    "architectures": [
      "DeepSleepNetModel",
      "USleepModel"
    ],
    "tensorPatterns": [
      "small_cnn",
      "large_cnn",
      "epoch_bilstm"
    ],
    "pipelineTags": [
      "token-classification"
    ],
    "repoKeywords": [
      "deepsleepnet",
      "u-sleep",
      "polysomnography"
    ],
    "stages": [
      {
        "id": "slp_time",
        "label": "Epoch-Level Fast Time-Domain Filterbank CNN Branch (30s Epoch)",
        "badge": "TIME WAVEFORM CNN",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B*N_epoch, D_t]",
        "formula": "z_t = MultiScaleCNN_30s(PSG_EEG_EOG_EMG_epoch)",
        "summary": "Detects short transient sleep waveforms inside 30-second polysomnography epochs (K-complexes, sleep spindles, rapid eye blinks).",
        "subModules": [
          "Fine+Coarse 1D Convs",
          "Spindle & K-Complex",
          "Epoch Feature Compress"
        ],
        "tensorPatterns": [
          "time_cnn"
        ],
        "previewKind": "bidirectional",
        "column": "left",
        "defaultRepeatCount": 3,
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "slp_freq",
        "label": "Epoch-Level Multitaper / STFT Spectral Power Ratio Branch",
        "badge": "SPECTRAL EPOCH CNN",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B*N_epoch, D_f]",
        "formula": "z_f = SpectralEncoder(Delta_Theta_Alpha_Sigma_Beta(PSG_epoch))",
        "summary": "Summarizes macroscopic frequency-band power shifts (e.g., slow-wave Delta dominance in N3 vs Theta/Alpha transitions).",
        "subModules": [
          "0.5-30Hz Polysomnography",
          "Delta/Alpha/Sigma Bands",
          "Spectral Epoch Vec"
        ],
        "tensorPatterns": [
          "freq_cnn"
        ],
        "previewKind": "bidirectional",
        "column": "right",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "slp_seq",
        "label": "Overnight Sequence Transformer / BiGRU Context Over 1,000 Epochs",
        "badge": "OVERNIGHT SEQ CONTEXT",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, N_epochs, D]",
        "formula": "H_night = SeqTransformer_or_BiGRU(Concat(z_t, z_f)_{1..960})",
        "summary": "Applies sleep architecture rules across the full 8-hour night timeline (90-min NREM->REM cycles and wake/N1 boundary continuity).",
        "subModules": [
          "8-Hour Cycle Context",
          "Ultradian REM Sequence",
          "Boundary Smooth Carry"
        ],
        "tensorPatterns": [
          "sequence_encoder",
          "gru"
        ],
        "previewKind": "bidirectional",
        "repeatCountKey": "num_layers",
        "defaultRepeatCount": 4,
        "edgesFrom": [
          "slp_time",
          "slp_freq"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "slp_head",
        "label": "Per-30s Epoch 5-Stage Hypnogram Head (Wake / N1 / N2 / N3 / REM)",
        "badge": "5-STAGE HYPNOGRAM",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, N_epochs, 5]",
        "formula": "Stage_t = Argmax(Softmax(Linear(H_night[t])))",
        "summary": "Labels every 30-second overnight epoch into AASM sleep stages, generating full clinical hypnograms and apnea metrics.",
        "subModules": [
          "5-Class AASM Logits",
          "HMM / Viterbi Smooth Opt",
          "Clinical Hypnogram"
        ],
        "tensorPatterns": [
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "slp_seq"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  },
  {
    "id": "biosignal.activity_recognition",
    "domainFamily": "biosignal",
    "title": "6-Axis IMU Accelerometer + Gyroscope HAR Net (Wearable HAR)",
    "priority": "P6",
    "status": "declarative_preview",
    "taskHeads": [
      "head.sequence_classification",
      "head.anomaly_score"
    ],
    "modelTypes": [
      "wearable_har",
      "imu_har"
    ],
    "architectures": [
      "IMUHARMotionModel",
      "WearableHARNet"
    ],
    "tensorPatterns": [
      "imu_conv",
      "gyro_proj",
      "accel_proj"
    ],
    "pipelineTags": [
      "audio-classification"
    ],
    "repoKeywords": [
      "har",
      "imu",
      "accelerometer",
      "fall-detection"
    ],
    "stages": [
      {
        "id": "har_in",
        "label": "Sliding Wearable Triaxial Accel + Gyroscope IMU Segment Stem",
        "badge": "IMU TRI-AXIAL STEM",
        "opKind": "spectral",
        "componentKind": "audio_frontend",
        "shapeExpr": "[B, 6_or_9, T_win]",
        "formula": "X_0 = GravityHighPass_Normalize([Acc_xyz, Gyro_xyz, Mag_xyz])",
        "summary": "Separates gravity DC tilt orientation from high-frequency dynamic body acceleration across 50-100Hz smartwatch/phone IMUs.",
        "subModules": [
          "Acc + Gyro Axis Pack",
          "Gravity Filter Split",
          "Sliding Window Norm"
        ],
        "tensorPatterns": [
          "conv1"
        ],
        "previewKind": "causal",
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "har_conv",
        "label": "Local Kinematic Motif 1D CNN / Depthwise Temporal Stem",
        "badge": "KINEMATIC MOTIF CNN",
        "opKind": "conv",
        "componentKind": "conv_pyramid",
        "shapeExpr": "[B, D, T/4]",
        "formula": "F_kin = Conv1d_ReLU_Pool(X_0) [Stride frequency capture]",
        "summary": "Detects cyclic footfalls, arm swings, sit-to-stand acceleration peaks, and rotational wrist turns.",
        "subModules": [
          "Axis Cross-Channel Conv",
          "Stride Gait Period",
          "Local Motif Features"
        ],
        "tensorPatterns": [
          "conv_blocks"
        ],
        "previewKind": "causal",
        "defaultRepeatCount": 3,
        "edgesFrom": [
          "har_in"
        ],
        "dimExpr": "C=C_base..C_max, D=D_enc"
      },
      {
        "id": "har_enc",
        "label": "Sensor-Channel Attention & Recurrent Temporal Context Stack",
        "badge": "IMU ATTN + STATE",
        "opKind": "attention",
        "componentKind": "attention_block",
        "shapeExpr": "[B, D]",
        "formula": "z_har = AttnPool(Transformer_or_BiLSTM(F_kin))",
        "summary": "Fuses multi-axis periodicity and wearable orientation invariance across 2-5 second motion windows.",
        "subModules": [
          "Temporal Motif Attn",
          "Orientation Robustness",
          "Activity Summary Pool"
        ],
        "tensorPatterns": [
          "transformer",
          "lstm"
        ],
        "previewKind": "bidirectional",
        "defaultRepeatCount": 2,
        "edgesFrom": [
          "har_conv"
        ],
        "dimExpr": "L_layers x D_enc (H_heads heads)"
      },
      {
        "id": "har_head",
        "label": "Human Activity Classification, Step Count & Fall Detection Head",
        "badge": "ACTIVITY / FALL HEAD",
        "opKind": "head",
        "componentKind": "task_head",
        "shapeExpr": "[B, K_activities]",
        "formula": "p_act = Softmax(Linear(z_har)) [Walk, Run, Stairs, Sit, Fall]",
        "summary": "Classifies everyday locomotion, workout reps, and high-sensitivity emergency elderly fall triggers on ultra-low-power MCUs.",
        "subModules": [
          "Activity Class Logits",
          "High-Recall Fall Alert",
          "TinyML MCU Ready"
        ],
        "tensorPatterns": [
          "fc",
          "classifier"
        ],
        "previewKind": "bidirectional",
        "edgesFrom": [
          "har_enc"
        ],
        "dimExpr": "D_enc -> task output"
      }
    ],
    "paramFormula": "transformer(L * (4H^2 + 2HI) + VH)"
  }
] as SubfamilyCatalogEntry[]
