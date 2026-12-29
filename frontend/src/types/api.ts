export type UserRole = "admin" | "lead_investigator" | "analyst" | "ml_engineer" | "auditor";

export interface UserProfile {
  id: string;
  username: string;
  email: string;
  role: UserRole;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  csrf_token: string;
  user: UserProfile;
  issued_at: string;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  app_version: string;
  timestamp: string;
}

export interface ReadinessDependency {
  status: string;
  dialect?: string | null;
  error?: string | null;
}

export interface ReadinessResponse {
  status: string;
  checks: Record<string, ReadinessDependency>;
  timestamp: string;
}

export interface ModuleStatusItem {
  key: string;
  name: string;
  implemented: boolean;
}

export interface SystemInfoResponse {
  app_name: string;
  app_version: string;
  environment: string;
  execution_profile: string;
  db_dialect: string;
  available_modules: string[];
  planned_modules: string[];
  modules: ModuleStatusItem[];
  timestamp: string;
}

export interface WorkspaceSummaryResponse {
  status: string;
  role: string;
  available_capabilities: string[];
  notice: string;
  timestamp: string;
}

export interface AuditLogEntry {
  id: string;
  actor_user_id: string | null;
  actor_username: string | null;
  actor_role: string | null;
  action: string;
  resource_type: string;
  resource_id: string | null;
  outcome: string;
  details_json: Record<string, unknown>;
  ip_address: string | null;
  request_id: string | null;
  created_at: string;
}

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface ApiErrorEnvelope {
  error: {
    code: string;
    message: string;
    details: Array<{ field?: string | null; issue: string }>;
    request_id?: string | null;
  };
}

export interface UserCreateInput {
  username: string;
  email: string;
  password: string;
  role: UserRole;
  is_active?: boolean;
}

export interface UserUpdateInput {
  role?: UserRole;
  is_active?: boolean;
}

export interface DatasetStatusResponse {
  dataset_name: string;
  display_name: string;
  source_url: string;
  is_synthetic: boolean;
  disclosure: string;
  raw_dataset_present: boolean;
  processed: boolean;
  profile: string | null;
  source_sha256: string | null;
  retained_rows: number | null;
  raw_rows_scanned: number | null;
  sampling_method: string | null;
  ingested_at_utc: string | null;
  available_artifacts: Record<string, boolean>;
}

export interface DatasetSummaryResponse {
  overview: {
    dataset_label: string;
    total_transactions: number;
    total_columns: number;
    memory_usage_mb: number;
    unique_orig_accounts: number;
    unique_dest_accounts: number;
    step_min: number;
    step_max: number;
    unique_steps: number;
    missing_values_total: number;
    duplicate_rows: number;
    fraudulent_transactions: number;
    genuine_transactions: number;
    overall_fraud_rate: number;
    overall_fraud_pct: number;
  };
  class_imbalance: {
    genuine_count: number;
    fraud_count: number;
    fraud_to_genuine_ratio: string;
    fraud_prevalence_pct: number;
    genuine_pct: number;
    why_accuracy_is_misleading: string;
  };
  amount_analysis: {
    min: number;
    max: number;
    mean: number;
    median: number;
    std: number;
    quantiles: Record<string, number>;
    high_value_above_p99_count: number;
    fraud_amount_mean: number;
    fraud_amount_median: number;
    genuine_amount_mean: number;
    genuine_amount_median: number;
  };
  balance_analysis: Record<string, unknown>;
  graph_exploration: {
    unique_nodes: number;
    transaction_edges: number;
    unique_account_relationships: number;
    repeated_relationship_edges: number;
    in_degree_distribution: Record<string, number>;
    out_degree_distribution: Record<string, number>;
    weakly_connected_components_count: number;
    largest_wcc_size: number;
    sampling: Record<string, unknown>;
    interpretation_note: string;
  } | null;
}

export interface DatasetQualityResponse {
  dataset_label: string;
  total_rows: number;
  total_columns: number;
  validation_passed: boolean;
  hard_error_count: number;
  invalid_data: Record<string, unknown>;
  valid_unusual_data: {
    exact_duplicate_rows: number;
    exact_duplicate_pct: number;
    zero_amount_rows: number;
    zero_amount_pct: number;
  };
  potential_fraud_indicators: {
    transfer_or_cash_out_rows: number;
    transfer_or_cash_out_pct: number;
    full_origin_balance_drain_rows: number;
    full_origin_balance_drain_pct: number;
  };
  simulator_behavior: {
    origin_balance_math_mismatch_rows: number;
    origin_balance_math_mismatch_pct: number;
    dest_balance_math_mismatch_rows: number;
    dest_balance_math_mismatch_pct: number;
    merchant_dest_zero_balance_rows: number;
    merchant_dest_zero_balance_pct: number;
    note: string;
  };
}

export interface TransactionTypeStat {
  type: string;
  transaction_count: number;
  share_of_transactions_pct: number;
  total_amount: number;
  average_amount: number;
  median_amount: number;
  fraud_count: number;
  within_type_fraud_rate_pct: number;
  share_of_all_fraud_pct: number;
  fraudulent_amount_sum: number;
}

export interface TransactionTypesResponse {
  dataset_label: string;
  items: TransactionTypeStat[];
}

export interface TemporalStepPoint {
  step: number;
  tx_count: number;
  fraud_count: number;
  fraud_rate_pct: number;
  total_amount: number;
}

export interface TemporalAnalysisResponse {
  dataset_label: string;
  note: string;
  step_count: number;
  peak_volume_step: TemporalStepPoint | null;
  peak_fraud_step: TemporalStepPoint | null;
  unusual_volume_spike_steps: number[];
  series: TemporalStepPoint[];
}

export interface SplitPartitionInfo {
  name: string;
  row_count: number;
  row_share: number;
  step_min: number;
  step_max: number;
  unique_steps: number;
  fraud_count: number;
  genuine_count: number;
  fraud_rate: number;
}

export interface DatasetSplitsResponse {
  dataset_version: string;
  source_sha256: string;
  created_at_utc: string;
  split_config: Record<string, unknown>;
  time_boundaries: Record<string, number[]>;
  partitions: Record<string, SplitPartitionInfo>;
  warnings: string[];
}

export interface FeatureStatusResponse {
  feature_version: string;
  generated: boolean;
  profile: string | null;
  feature_count: number | null;
  row_counts: Record<string, number> | null;
  dataset_version: string | null;
  original_dataset_sha256: string | null;
  generated_at_utc: string | null;
  available_artifacts: Record<string, boolean>;
}

export interface FeatureSummaryResponse {
  feature_version: string;
  feature_count: number;
  row_counts: Record<string, number>;
  category_counts: Record<string, number>;
  preprocessing_version: string;
  profile: string;
}

export interface FeatureRegistryItem {
  name: string;
  category: string;
  description: string;
  formula: string;
  dtype: string;
  historical_window: string;
  leakage_risk: string;
}

export interface FeatureRegistryResponse {
  version: string;
  feature_count: number;
  features: FeatureRegistryItem[];
}

export interface FeatureGroupsResponse {
  version: string;
  groups: Record<
    string,
    {
      description: string;
      feature_count: number;
      features: string[];
      reserved?: boolean;
    }
  >;
}

export interface FeatureQualityResponse {
  partition: string;
  row_count: number;
  feature_count: number;
  missing_value_pct: Record<string, number>;
  infinite_value_counts: Record<string, number>;
  constant_features: string[];
  near_constant_features: string[];
  duplicate_feature_pairs: string[][];
  high_correlation_pairs: Array<{
    feature_a: string;
    feature_b: string;
    abs_pearson_r: number;
  }>;
  cold_start_stats: {
    origin_cold_start_pct: number;
    destination_cold_start_pct: number;
  };
  group_dimensionality: Record<string, number>;
  sample_numeric_distributions: Record<
    string,
    { min: number; median: number; mean: number; std: number; max: number }
  >;
  zero_sparsity_pct_top15: Record<string, number>;
  note: string;
}

export interface FeatureBenchmarksResponse {
  profile: string;
  feature_version: string;
  transactions_processed: number;
  split_counts: Record<string, number>;
  generated_feature_count: number;
  execution_duration_seconds: number;
  throughput_tx_per_second: number;
  peak_traced_memory_mb: number;
  state_summary: Record<string, number>;
  output_sizes_mb: Record<string, number>;
  measured_at_utc: string;
}

export interface ClassificationMetrics {
  threshold: number;
  pr_auc: number;
  pr_auc_definition: string;
  roc_auc: number;
  precision: number;
  recall: number;
  f1_score: number;
  accuracy: number;
  balanced_accuracy: number;
  fpr: number;
  fnr: number;
  brier_score: number;
  expected_cost_loss: number;
  cost_fp: number;
  cost_fn: number;
  predicted_alerts: number;
  missed_fraud: number;
  confusion_matrix: {
    tp: number;
    fp: number;
    tn: number;
    fn: number;
  };
}

export interface InferenceBenchmark {
  batch_rows: number;
  batch_duration_ms: number;
  batch_throughput_tx_per_sec: number;
  single_samples: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  latency_p99_ms: number;
}

export interface CandidateModelRow {
  model_id: string;
  model_key: string;
  display_name: string;
  imbalance_strategy: string;
  requires_scaling: boolean;
  best_params: Record<string, unknown>;
  training_duration_seconds: number;
  artifact_size_mb: number;
  validation_metrics: ClassificationMetrics;
  inference_benchmark: InferenceBenchmark;
}

export interface SelectedModelArtifact {
  model_id: string;
  model_version: string;
  source_candidate_id: string;
  model_key: string;
  display_name: string;
  imbalance_strategy: string;
  requires_scaling: boolean;
  calibration_method: string;
  selected_threshold: number;
  training_duration_seconds: number;
  artifact_size_mb: number;
  artifact_sha256: string;
  validation_metrics: ClassificationMetrics;
  test_metrics: ClassificationMetrics;
  inference_benchmark: InferenceBenchmark;
}

export interface ModelStatusResponse {
  profile: string | null;
  trained: boolean;
  selected_model_id: string | null;
  selected_candidate_id: string | null;
  dataset_version: string | null;
  feature_version: string | null;
  updated_at_utc: string | null;
  available_artifacts: Record<string, boolean>;
}

export interface ModelVersionsResponse {
  profile: string;
  dataset_version: string;
  feature_version: string;
  updated_at_utc: string;
  selected_model_id: string;
  selected_candidate_id: string;
  selected_model: SelectedModelArtifact;
  models: CandidateModelRow[];
}

export interface ModelMetricsResponse {
  profile: string;
  dataset_version: string;
  feature_version: string;
  selected_model_id: string;
  selected_candidate_id: string;
  selected_model: SelectedModelArtifact;
  candidate_models: CandidateModelRow[];
}

export interface ModelCurveSample {
  pr_curve: Array<{ recall: number; precision: number }>;
  roc_curve: Array<{ fpr: number; tpr: number }>;
}

export interface ModelComparisonResponse {
  dataset_version: string;
  feature_version: string;
  selection_criterion: string;
  selected_candidate_id: string;
  selected_model: SelectedModelArtifact;
  models: CandidateModelRow[];
  validation_curves: Record<string, ModelCurveSample>;
  test_curves: ModelCurveSample;
}

export interface CalibrationMethodResult {
  brier_score: number;
  mean_abs_calibration_error: number;
  mean_predicted_prob: number;
  observed_positive_rate: number;
  reliability_bins: Array<{ mean_predicted: number; fraction_positive: number }>;
}

export interface ErrorBreakdownReport {
  split: string;
  threshold: number;
  total_rows: number;
  tp_count: number;
  fp_count: number;
  fn_count: number;
  fp_mean_prob: number;
  fn_mean_prob: number;
  by_transaction_type: Array<{
    type: string;
    total: number;
    actual_fraud: number;
    tp: number;
    fp: number;
    fn: number;
  }>;
  by_amount_bucket: Array<{
    bucket: string;
    total: number;
    actual_fraud: number;
    tp: number;
    fp: number;
    fn: number;
  }>;
  cold_start_breakdown: Record<string, number>;
  limitations: string[];
}

export interface ModelEvaluationResponse {
  selected_model_id: string;
  selected_candidate_id: string;
  calibration: {
    best_method: string;
    selection_criterion: string;
    methods: Record<string, CalibrationMethodResult>;
    note: string;
  };
  error_analysis: {
    validation: ErrorBreakdownReport;
    test: ErrorBreakdownReport;
  };
}

export interface ThresholdSweepPoint {
  threshold: number;
  precision: number;
  recall: number;
  f1_score: number;
  fpr: number;
  predicted_alerts: number;
  missed_fraud: number;
  expected_cost_loss: number;
}

export interface ThresholdAnalysisResponse {
  selection_policy: string;
  cost_fp: number;
  cost_fn: number;
  selected_threshold: number;
  selected_validation_metrics: ThresholdSweepPoint;
  best_f1_threshold: number;
  best_f1_validation_metrics: ThresholdSweepPoint;
  default_05_validation_metrics: ThresholdSweepPoint;
  sweep: ThresholdSweepPoint[];
}

export interface AblationResponse {
  base_model: string;
  groups: Array<{
    group_name: string;
    base_model: string;
    feature_count: number;
    training_duration_seconds: number;
    validation_pr_auc: number;
    validation_roc_auc: number;
    validation_f1: number;
    validation_brier: number;
  }>;
}

export interface ModelBenchmarksResponse {
  profile: string;
  total_pipeline_duration_seconds: number;
  peak_traced_memory_mb: number;
  split_sizes: Record<string, number>;
  models: Array<
    InferenceBenchmark & {
      model_id: string;
      display_name: string;
      training_duration_seconds: number;
      artifact_size_mb: number;
    }
  >;
  selected_model_test_latency: InferenceBenchmark;
  figures: string[];
  measured_at_utc: string;
}

export interface AnomalyStatusResponse {
  profile: string | null;
  trained: boolean;
  selected_detector_id: string | null;
  selected_candidate_id: string | null;
  dataset_version: string | null;
  feature_version: string | null;
  updated_at_utc: string | null;
  available_artifacts: Record<string, boolean>;
}

export interface CandidateDetectorRow {
  detector_id: string;
  detector_key: string;
  display_name: string;
  label_assisted_novelty: boolean;
  requires_scaling: boolean;
  train_rows_used: number;
  training_duration_seconds: number;
  artifact_size_mb: number;
  default_train_p99_threshold: number;
  validation_metrics: ClassificationMetrics;
  inference_benchmark: InferenceBenchmark;
}

export interface SelectedDetectorArtifact {
  detector_id: string;
  detector_version: string;
  source_detector_id: string;
  detector_key: string;
  display_name: string;
  requires_scaling: boolean;
  selected_threshold: number;
  training_duration_seconds: number;
  artifact_size_mb: number;
  artifact_sha256: string;
  normalizer: Record<string, number>;
  validation_metrics: ClassificationMetrics;
  test_metrics: ClassificationMetrics;
  inference_benchmark: InferenceBenchmark;
}

export interface AnomalySummaryResponse {
  profile: string;
  dataset_version: string;
  feature_version: string;
  selected_detector_id: string;
  selected_candidate_id: string;
  selected_detector: SelectedDetectorArtifact;
  split_sizes: Record<string, number>;
  total_pipeline_duration_seconds: number;
  peak_traced_memory_mb: number;
  limitations: string[];
}

export interface AnomalyComparisonResponse {
  dataset_version: string;
  feature_version: string;
  selection_criterion: string;
  selected_candidate_id: string;
  selected_detector: SelectedDetectorArtifact;
  detectors: CandidateDetectorRow[];
  validation_curves: Record<string, ModelCurveSample>;
  feature_group_comparison: Array<{
    group_name: string;
    feature_count: number;
    training_duration_seconds: number;
    validation_pr_auc: number;
    validation_roc_auc: number;
    validation_f1_at_p99: number;
    validation_fpr_at_p99: number;
  }>;
}

export interface ScoreDistributionSplit {
  overall: { count: number; mean: number; median: number; p95: number; p99: number; max: number };
  genuine: { count: number; mean: number; median: number; p95: number; p99: number; max: number };
  fraud: { count: number; mean: number; median: number; p95: number; p99: number; max: number };
  histogram: Array<{ bin_start: number; bin_end: number; count: number }>;
}

export interface AnomalyDistributionsResponse {
  detector_id: string;
  display_name: string;
  score_disclaimer: string;
  validation: ScoreDistributionSplit;
  test: ScoreDistributionSplit;
}

export interface AnomalyThresholdRow {
  strategy: string;
  threshold_score: number;
  precision: number;
  recall: number;
  f1_score: number;
  fpr: number;
  predicted_alerts: number;
  alert_rate_pct: number;
  missed_fraud: number;
  expected_cost_loss: number;
}

export interface AnomalyThresholdAnalysisResponse {
  selection_reason: string;
  cost_fp: number;
  cost_fn: number;
  max_alert_rate_pct: number;
  selected_threshold: number;
  selected_validation_metrics: AnomalyThresholdRow;
  capacity_budget_metrics: AnomalyThresholdRow;
  best_f1_metrics: AnomalyThresholdRow;
  training_percentile_strategies: AnomalyThresholdRow[];
  sweep: AnomalyThresholdRow[];
}

export interface OverlapSplitReport {
  split: string;
  total_rows: number;
  total_fraud: number;
  detected_by_both: number;
  detected_only_supervised: number;
  detected_only_anomaly: number;
  missed_by_both: number;
  supervised_alerts: number;
  anomaly_alerts: number;
  combined_union_alerts: number;
  supervised_fp: number;
  anomaly_fp: number;
  additional_genuine_fp_from_anomaly: number;
  additional_alert_volume_pct: number;
  justifies_additional_fp_at_25_to_1_cost: boolean;
  assessment: string;
}

export interface SupervisedVsUnsupervisedResponse {
  supervised_model: {
    available: boolean;
    model_id?: string;
    display_name?: string;
    threshold?: number;
  };
  anomaly_detector: {
    detector_id: string;
    display_name: string;
    threshold: number;
  };
  validation: OverlapSplitReport | null;
  test: OverlapSplitReport | null;
}

export interface AnomalyEvaluationResponse {
  profile: string;
  total_pipeline_duration_seconds: number;
  peak_traced_memory_mb: number;
  split_sizes: Record<string, number>;
  selected_detector: SelectedDetectorArtifact;
  validation_breakdown: {
    by_transaction_type: Array<{
      type: string;
      total: number;
      flagged_anomalies: number;
      anomaly_rate_pct: number;
      flagged_fraud: number;
      flagged_genuine: number;
      mean_anomaly_score: number;
    }>;
    by_step: Array<{
      step: number;
      total: number;
      flagged_anomalies: number;
      anomaly_rate_pct: number;
      mean_anomaly_score: number;
    }>;
  };
  test_breakdown: {
    by_transaction_type: Array<{
      type: string;
      total: number;
      flagged_anomalies: number;
      anomaly_rate_pct: number;
      flagged_fraud: number;
      flagged_genuine: number;
      mean_anomaly_score: number;
    }>;
    by_step: Array<{
      step: number;
      total: number;
      flagged_anomalies: number;
      anomaly_rate_pct: number;
      mean_anomaly_score: number;
    }>;
  };
  novel_behavior_experiments: {
    is_synthetic: boolean;
    disclaimer?: string;
    scenarios: Array<{
      scenario: string;
      is_synthetic: boolean;
      tx_type: string;
      amount: number;
      raw_anomaly_score: number;
      normalized_anomaly_score: number;
      flagged_at_selected_threshold: boolean;
      behavioral_indicators: string[];
    }>;
  };
  limitations: string[];
  figures: string[];
  measured_at_utc: string;
}

export interface GraphStatusResponse {
  profile: string | null;
  ready: boolean;
  dataset_version: string | null;
  feature_version: string | null;
  graph_nodes: number | null;
  graph_agg_edges: number | null;
  graph_multi_edges: number | null;
  updated_at_utc: string | null;
  available_artifacts: Record<string, boolean>;
}

export interface GraphSummaryResponse {
  updated_at_utc: string;
  profile: string;
  dataset_version: string;
  feature_version: string;
  graph_nodes: number;
  graph_agg_edges: number;
  graph_multi_edges: number;
  new_graph_features_count: number;
  total_feature_set_e_count: number;
  pattern_candidates_count: number;
  pattern_counts_by_type: Record<string, number>;
  fraud_ring_candidates_count: number;
  default_sample_account: string;
  index_size_mb: number;
  limitations: string[];
}

export interface GraphNodeItem {
  id: string;
  is_target: boolean;
  hop_distance: number;
  in_degree: number;
  out_degree: number;
  in_volume: number;
  out_volume: number;
  wcc_size: number;
  scc_size: number;
  community_id: number;
  pagerank: number;
  is_flagged_pattern: boolean;
  pattern_types: string[];
}

export interface GraphEdgeItem {
  tx_id: string;
  source: string;
  target: string;
  amount: number;
  tx_type: string;
  step: number;
  is_reciprocal: boolean;
}

export interface GraphChronologicalPath {
  accounts: string[];
  tx_ids: string[];
  steps: number[];
  amounts: number[];
  hop_count: number;
}

export interface GraphPatternCandidate {
  pattern_id: string;
  pattern_type: string;
  involved_accounts: string[];
  supporting_tx_ids: string[];
  time_window: { step_min: number; step_max: number };
  pattern_strength: number;
  evidence_summary: string;
  rule_version: string;
}

export interface GraphFraudRingCandidate {
  candidate_id: string;
  account_count: number;
  supporting_tx_count: number;
  total_volume: number;
  density: number;
  structural_patterns: string[];
  step_min: number;
  step_max: number;
  supporting_tx_ids: string[];
  accounts: string[];
  notice: string;
}

export interface GraphInvestigationResponse {
  account_id: string;
  found: boolean;
  hops: number;
  direction: string;
  graph_snapshot_version: string;
  graph_risk_signal: number;
  graph_risk_disclaimer: string;
  connectivity_disclaimer: string;
  indicators: string[];
  relationship_summary: {
    in_degree: number;
    out_degree: number;
    in_volume: number;
    out_volume: number;
    reciprocal_counterparties: number;
    community_size: number;
    scc_size: number;
    wcc_size: number;
    pagerank: number;
  };
  nodes: GraphNodeItem[];
  edges: GraphEdgeItem[];
  chronological_paths: GraphChronologicalPath[];
  matched_patterns: GraphPatternCandidate[];
  supporting_tx_ids: string[];
  query_duration_ms: number;
}

export interface GraphTransactionEvidenceResponse {
  tx_id: string;
  step: number;
  tx_type: string;
  amount: number;
  nameOrig: string;
  nameDest: string;
  graph_snapshot_version: string;
  graph_risk_signal: number;
  indicators: string[];
  graph_feature_vector: Record<string, number>;
  matched_patterns: GraphPatternCandidate[];
}

export interface GraphModelComparisonResponse {
  base_model: string;
  validation_pr_auc_delta_c_to_d: number;
  test_pr_auc_delta_c_to_d: number;
  extra_test_tp_detected: number;
  verdict: string;
  experiments: Array<{
    experiment: string;
    model_id: string;
    model_key: string;
    feature_count: number;
    training_duration_seconds: number;
    avg_inference_ms_per_tx: number;
    selected_threshold: number;
    validation_metrics: ClassificationMetrics;
    test_metrics: ClassificationMetrics;
  }>;
}

export interface GraphBenchmarksResponse {
  profile: string;
  graph_feature_build_seconds: number;
  pattern_detection_seconds: number;
  ml_experiments_seconds: number;
  total_pipeline_duration_seconds: number;
  peak_traced_memory_mb: number;
  sample_investigation_account: string;
  sample_investigation_latency_ms: number;
  graph_index_size_mb: number;
  synthetic_pattern_tests?: {
    is_synthetic: boolean;
    expected_patterns: number;
    correctly_detected: number;
    missed_patterns: string[];
    incorrect_normal_detections: number;
    execution_time_ms: number;
  };
  measured_at_utc: string;
}
