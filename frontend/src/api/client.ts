import type {
  AnomalyComparisonResponse,
  AnomalyDistributionsResponse,
  AnomalyEvaluationResponse,
  AnomalyStatusResponse,
  AnomalySummaryResponse,
  AnomalyThresholdAnalysisResponse,
  ApiErrorEnvelope,
  AuditLogEntry,
  GraphBenchmarksResponse,
  GraphFraudRingCandidate,
  GraphInvestigationResponse,
  GraphModelComparisonResponse,
  GraphPatternCandidate,
  GraphStatusResponse,
  GraphSummaryResponse,
  GraphTransactionEvidenceResponse,
  SupervisedVsUnsupervisedResponse,
  DatasetQualityResponse,
  DatasetSplitsResponse,
  DatasetStatusResponse,
  DatasetSummaryResponse,
  FeatureBenchmarksResponse,
  FeatureGroupsResponse,
  FeatureQualityResponse,
  FeatureRegistryResponse,
  FeatureStatusResponse,
  FeatureSummaryResponse,
  AblationResponse,
  ModelBenchmarksResponse,
  ModelComparisonResponse,
  ModelEvaluationResponse,
  ModelMetricsResponse,
  ModelStatusResponse,
  ModelVersionsResponse,
  PaginatedResponse,
  ThresholdAnalysisResponse,
  ReadinessResponse,
  SystemInfoResponse,
  TemporalAnalysisResponse,
  TokenResponse,
  TransactionTypesResponse,
  UserCreateInput,
  UserProfile,
  UserUpdateInput,
  WorkspaceSummaryResponse,
} from "../types/api";

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8000").replace(
  /\/+$/,
  "",
);
const API_V1_PREFIX = "/api/v1";

export class ApiClientError extends Error {
  status: number;
  code: string;
  details: Array<{ field?: string | null; issue: string }>;
  requestId: string | null;
  isNetworkError: boolean;

  constructor(params: {
    message: string;
    status: number;
    code: string;
    details?: Array<{ field?: string | null; issue: string }>;
    requestId?: string | null;
    isNetworkError?: boolean;
  }) {
    super(params.message);
    this.name = "ApiClientError";
    this.status = params.status;
    this.code = params.code;
    this.details = params.details ?? [];
    this.requestId = params.requestId ?? null;
    this.isNetworkError = params.isNetworkError ?? false;
  }
}

function getCookieValue(name: string): string | null {
  if (typeof document === "undefined") {
    return null;
  }
  const cookies = document.cookie ? document.cookie.split("; ") : [];
  for (const item of cookies) {
    const idx = item.indexOf("=");
    if (idx === -1) continue;
    const key = decodeURIComponent(item.slice(0, idx));
    if (key === name) {
      return decodeURIComponent(item.slice(idx + 1));
    }
  }
  return null;
}

class ApiClient {
  private accessToken: string | null = null;
  private csrfToken: string | null = null;
  private refreshPromise: Promise<TokenResponse | null> | null = null;
  private onSessionExpired: (() => void) | null = null;
  private onTokenRefreshed: ((tokenData: TokenResponse) => void) | null = null;
  private onNetworkStatusChange: ((connected: boolean) => void) | null = null;

  setSessionCallbacks(callbacks: {
    onSessionExpired?: () => void;
    onTokenRefreshed?: (tokenData: TokenResponse) => void;
    onNetworkStatusChange?: (connected: boolean) => void;
  }): void {
    this.onSessionExpired = callbacks.onSessionExpired ?? null;
    this.onTokenRefreshed = callbacks.onTokenRefreshed ?? null;
    this.onNetworkStatusChange = callbacks.onNetworkStatusChange ?? null;
  }

  setTokens(accessToken: string | null, csrfToken: string | null = null): void {
    this.accessToken = accessToken;
    this.csrfToken = csrfToken;
  }

  hasCsrfCookie(): boolean {
    return Boolean(this.csrfToken || getCookieValue("fg_csrf_token"));
  }

  private getEffectiveCsrfToken(): string | null {
    return getCookieValue("fg_csrf_token") || this.csrfToken;
  }

  async request<T>(
    path: string,
    options: {
      method?: string;
      body?: unknown;
      signal?: AbortSignal;
      skipAuth?: boolean;
      skipRefresh?: boolean;
      headers?: Record<string, string>;
    } = {},
  ): Promise<T> {
    const method = options.method ?? "GET";
    const headers: Record<string, string> = {
      ...(options.headers ?? {}),
    };

    if (options.body !== undefined) {
      headers["Content-Type"] = "application/json";
    }
    if (!options.skipAuth && this.accessToken) {
      headers["Authorization"] = `Bearer ${this.accessToken}`;
    }

    let response: Response;
    try {
      response = await fetch(`${API_BASE_URL}${path}`, {
        method,
        headers,
        body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
        credentials: "include",
        signal: options.signal,
      });
      this.onNetworkStatusChange?.(true);
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        throw error;
      }
      this.onNetworkStatusChange?.(false);
      throw new ApiClientError({
        message: "Unable to reach FraudGraph AI backend service.",
        status: 0,
        code: "NETWORK_DISCONNECTED",
        isNetworkError: true,
      });
    }

    if (
      response.status === 401 &&
      !options.skipRefresh &&
      !options.skipAuth &&
      !path.endsWith("/auth/login") &&
      !path.endsWith("/auth/refresh") &&
      !path.endsWith("/auth/logout")
    ) {
      const refreshed = await this.refreshAccessToken();
      if (refreshed) {
        return this.request<T>(path, { ...options, skipRefresh: true });
      }
      this.onSessionExpired?.();
    }

    if (!response.ok) {
      let parsedError: ApiErrorEnvelope["error"] | null = null;
      try {
        const json = (await response.json()) as Partial<ApiErrorEnvelope>;
        if (json && json.error) {
          parsedError = json.error;
        }
      } catch {
        // Fallback when response body is non-JSON
      }
      throw new ApiClientError({
        message: parsedError?.message ?? `Request failed with status ${response.status}.`,
        status: response.status,
        code: parsedError?.code ?? `HTTP_${response.status}`,
        details: parsedError?.details ?? [],
        requestId: parsedError?.request_id ?? response.headers.get("X-Request-ID"),
      });
    }

    if (response.status === 204) {
      return undefined as T;
    }

    return (await response.json()) as T;
  }

  async refreshAccessToken(): Promise<TokenResponse | null> {
    if (this.refreshPromise) {
      return this.refreshPromise;
    }

    const csrf = this.getEffectiveCsrfToken();
    if (!csrf) {
      return null;
    }

    this.refreshPromise = (async () => {
      try {
        const data = await this.request<TokenResponse>(`${API_V1_PREFIX}/auth/refresh`, {
          method: "POST",
          skipAuth: true,
          skipRefresh: true,
          headers: { "X-CSRF-Token": csrf },
        });
        this.accessToken = data.access_token;
        this.csrfToken = data.csrf_token;
        this.onTokenRefreshed?.(data);
        return data;
      } catch {
        this.accessToken = null;
        this.csrfToken = null;
        return null;
      } finally {
        this.refreshPromise = null;
      }
    })();

    return this.refreshPromise;
  }

  async login(username: string, password: string): Promise<TokenResponse> {
    const data = await this.request<TokenResponse>(`${API_V1_PREFIX}/auth/login`, {
      method: "POST",
      body: { username, password },
      skipAuth: true,
      skipRefresh: true,
    });
    this.accessToken = data.access_token;
    this.csrfToken = data.csrf_token;
    return data;
  }

  async logout(): Promise<void> {
    const csrf = this.getEffectiveCsrfToken();
    try {
      await this.request<void>(`${API_V1_PREFIX}/auth/logout`, {
        method: "POST",
        skipRefresh: true,
        headers: csrf ? { "X-CSRF-Token": csrf } : {},
      });
    } finally {
      this.accessToken = null;
      this.csrfToken = null;
    }
  }

  getMe(signal?: AbortSignal): Promise<UserProfile> {
    return this.request<UserProfile>(`${API_V1_PREFIX}/auth/me`, { signal });
  }

  getReadiness(signal?: AbortSignal): Promise<ReadinessResponse> {
    return this.request<ReadinessResponse>("/ready", {
      signal,
      skipAuth: true,
      skipRefresh: true,
    });
  }

  getSystemInfo(signal?: AbortSignal): Promise<SystemInfoResponse> {
    return this.request<SystemInfoResponse>(`${API_V1_PREFIX}/system/info`, { signal });
  }

  getWorkspaceSummary(signal?: AbortSignal): Promise<WorkspaceSummaryResponse> {
    return this.request<WorkspaceSummaryResponse>(`${API_V1_PREFIX}/workspace/summary`, {
      signal,
    });
  }

  listAuditLogs(
    params: { limit?: number; offset?: number; action?: string; outcome?: string } = {},
    signal?: AbortSignal,
  ): Promise<PaginatedResponse<AuditLogEntry>> {
    const query = new URLSearchParams();
    if (params.limit !== undefined) query.set("limit", String(params.limit));
    if (params.offset !== undefined) query.set("offset", String(params.offset));
    if (params.action) query.set("action", params.action);
    if (params.outcome) query.set("outcome", params.outcome);
    const suffix = query.toString() ? `?${query.toString()}` : "";
    return this.request<PaginatedResponse<AuditLogEntry>>(`${API_V1_PREFIX}/audit-logs${suffix}`, {
      signal,
    });
  }

  listUsers(
    params: { limit?: number; offset?: number } = {},
    signal?: AbortSignal,
  ): Promise<PaginatedResponse<UserProfile>> {
    const query = new URLSearchParams();
    if (params.limit !== undefined) query.set("limit", String(params.limit));
    if (params.offset !== undefined) query.set("offset", String(params.offset));
    const suffix = query.toString() ? `?${query.toString()}` : "";
    return this.request<PaginatedResponse<UserProfile>>(`${API_V1_PREFIX}/users${suffix}`, {
      signal,
    });
  }

  createUser(input: UserCreateInput): Promise<UserProfile> {
    return this.request<UserProfile>(`${API_V1_PREFIX}/users`, {
      method: "POST",
      body: input,
    });
  }

  updateUser(userId: string, input: UserUpdateInput): Promise<UserProfile> {
    return this.request<UserProfile>(`${API_V1_PREFIX}/users/${userId}`, {
      method: "PATCH",
      body: input,
    });
  }

  getDatasetStatus(signal?: AbortSignal): Promise<DatasetStatusResponse> {
    return this.request<DatasetStatusResponse>(`${API_V1_PREFIX}/datasets/status`, { signal });
  }

  getDatasetSummary(signal?: AbortSignal): Promise<DatasetSummaryResponse> {
    return this.request<DatasetSummaryResponse>(`${API_V1_PREFIX}/datasets/summary`, { signal });
  }

  getDatasetQuality(signal?: AbortSignal): Promise<DatasetQualityResponse> {
    return this.request<DatasetQualityResponse>(`${API_V1_PREFIX}/datasets/quality`, { signal });
  }

  getDatasetTransactionTypes(signal?: AbortSignal): Promise<TransactionTypesResponse> {
    return this.request<TransactionTypesResponse>(`${API_V1_PREFIX}/datasets/transaction-types`, {
      signal,
    });
  }

  getDatasetTemporalAnalysis(signal?: AbortSignal): Promise<TemporalAnalysisResponse> {
    return this.request<TemporalAnalysisResponse>(`${API_V1_PREFIX}/datasets/temporal-analysis`, {
      signal,
    });
  }

  getDatasetSplits(signal?: AbortSignal): Promise<DatasetSplitsResponse> {
    return this.request<DatasetSplitsResponse>(`${API_V1_PREFIX}/datasets/splits`, { signal });
  }

  getFeatureStatus(signal?: AbortSignal): Promise<FeatureStatusResponse> {
    return this.request<FeatureStatusResponse>(`${API_V1_PREFIX}/features/status`, { signal });
  }

  getFeatureSummary(signal?: AbortSignal): Promise<FeatureSummaryResponse> {
    return this.request<FeatureSummaryResponse>(`${API_V1_PREFIX}/features/summary`, { signal });
  }

  getFeatureRegistry(signal?: AbortSignal): Promise<FeatureRegistryResponse> {
    return this.request<FeatureRegistryResponse>(`${API_V1_PREFIX}/features/registry`, { signal });
  }

  getFeatureGroups(signal?: AbortSignal): Promise<FeatureGroupsResponse> {
    return this.request<FeatureGroupsResponse>(`${API_V1_PREFIX}/features/groups`, { signal });
  }

  getFeatureQuality(signal?: AbortSignal): Promise<FeatureQualityResponse> {
    return this.request<FeatureQualityResponse>(`${API_V1_PREFIX}/features/quality`, { signal });
  }

  getFeatureBenchmarks(signal?: AbortSignal): Promise<FeatureBenchmarksResponse> {
    return this.request<FeatureBenchmarksResponse>(`${API_V1_PREFIX}/features/benchmarks`, {
      signal,
    });
  }

  getModelStatus(signal?: AbortSignal): Promise<ModelStatusResponse> {
    return this.request<ModelStatusResponse>(`${API_V1_PREFIX}/models/status`, { signal });
  }

  getModelVersions(signal?: AbortSignal): Promise<ModelVersionsResponse> {
    return this.request<ModelVersionsResponse>(`${API_V1_PREFIX}/models/versions`, { signal });
  }

  getModelMetrics(signal?: AbortSignal): Promise<ModelMetricsResponse> {
    return this.request<ModelMetricsResponse>(`${API_V1_PREFIX}/models/metrics`, { signal });
  }

  getModelComparison(signal?: AbortSignal): Promise<ModelComparisonResponse> {
    return this.request<ModelComparisonResponse>(`${API_V1_PREFIX}/models/comparison`, { signal });
  }

  getModelEvaluation(signal?: AbortSignal): Promise<ModelEvaluationResponse> {
    return this.request<ModelEvaluationResponse>(`${API_V1_PREFIX}/models/evaluation`, { signal });
  }

  getModelThresholdAnalysis(signal?: AbortSignal): Promise<ThresholdAnalysisResponse> {
    return this.request<ThresholdAnalysisResponse>(`${API_V1_PREFIX}/models/threshold-analysis`, {
      signal,
    });
  }

  getModelAblation(signal?: AbortSignal): Promise<AblationResponse> {
    return this.request<AblationResponse>(`${API_V1_PREFIX}/models/ablation`, { signal });
  }

  getModelBenchmarks(signal?: AbortSignal): Promise<ModelBenchmarksResponse> {
    return this.request<ModelBenchmarksResponse>(`${API_V1_PREFIX}/models/benchmarks`, { signal });
  }

  getAnomalyStatus(signal?: AbortSignal): Promise<AnomalyStatusResponse> {
    return this.request<AnomalyStatusResponse>(`${API_V1_PREFIX}/anomaly/status`, { signal });
  }

  getAnomalySummary(signal?: AbortSignal): Promise<AnomalySummaryResponse> {
    return this.request<AnomalySummaryResponse>(`${API_V1_PREFIX}/anomaly/summary`, { signal });
  }

  getAnomalyComparison(signal?: AbortSignal): Promise<AnomalyComparisonResponse> {
    return this.request<AnomalyComparisonResponse>(`${API_V1_PREFIX}/anomaly/comparison`, {
      signal,
    });
  }

  getAnomalyDistributions(signal?: AbortSignal): Promise<AnomalyDistributionsResponse> {
    return this.request<AnomalyDistributionsResponse>(`${API_V1_PREFIX}/anomaly/distributions`, {
      signal,
    });
  }

  getAnomalyThresholdAnalysis(signal?: AbortSignal): Promise<AnomalyThresholdAnalysisResponse> {
    return this.request<AnomalyThresholdAnalysisResponse>(
      `${API_V1_PREFIX}/anomaly/threshold-analysis`,
      { signal },
    );
  }

  getAnomalySupervisedComparison(signal?: AbortSignal): Promise<SupervisedVsUnsupervisedResponse> {
    return this.request<SupervisedVsUnsupervisedResponse>(
      `${API_V1_PREFIX}/anomaly/supervised-comparison`,
      { signal },
    );
  }

  getAnomalyEvaluation(signal?: AbortSignal): Promise<AnomalyEvaluationResponse> {
    return this.request<AnomalyEvaluationResponse>(`${API_V1_PREFIX}/anomaly/evaluation`, {
      signal,
    });
  }

  getGraphStatus(signal?: AbortSignal): Promise<GraphStatusResponse> {
    return this.request<GraphStatusResponse>(`${API_V1_PREFIX}/graph/status`, { signal });
  }

  getGraphSummary(signal?: AbortSignal): Promise<GraphSummaryResponse> {
    return this.request<GraphSummaryResponse>(`${API_V1_PREFIX}/graph/summary`, { signal });
  }

  investigateAccount(
    accountId: string,
    params: {
      hops?: number;
      direction?: string;
      tx_type?: string;
      min_amount?: number;
      step_min?: number;
      step_max?: number;
    } = {},
    signal?: AbortSignal,
  ): Promise<GraphInvestigationResponse> {
    const query = new URLSearchParams();
    if (params.hops !== undefined) query.set("hops", String(params.hops));
    if (params.direction) query.set("direction", params.direction);
    if (params.tx_type) query.set("tx_type", params.tx_type);
    if (params.min_amount !== undefined && params.min_amount > 0) {
      query.set("min_amount", String(params.min_amount));
    }
    if (params.step_min !== undefined) query.set("step_min", String(params.step_min));
    if (params.step_max !== undefined) query.set("step_max", String(params.step_max));
    const suffix = query.toString() ? `?${query.toString()}` : "";
    return this.request<GraphInvestigationResponse>(
      `${API_V1_PREFIX}/graph/investigate/${encodeURIComponent(accountId)}${suffix}`,
      { signal },
    );
  }

  getGraphPatterns(
    params: { limit?: number; offset?: number; pattern_type?: string } = {},
    signal?: AbortSignal,
  ): Promise<PaginatedResponse<GraphPatternCandidate>> {
    const query = new URLSearchParams();
    if (params.limit !== undefined) query.set("limit", String(params.limit));
    if (params.offset !== undefined) query.set("offset", String(params.offset));
    if (params.pattern_type) query.set("pattern_type", params.pattern_type);
    const suffix = query.toString() ? `?${query.toString()}` : "";
    return this.request<PaginatedResponse<GraphPatternCandidate>>(
      `${API_V1_PREFIX}/graph/patterns${suffix}`,
      { signal },
    );
  }

  getGraphRings(
    params: { limit?: number; offset?: number } = {},
    signal?: AbortSignal,
  ): Promise<PaginatedResponse<GraphFraudRingCandidate>> {
    const query = new URLSearchParams();
    if (params.limit !== undefined) query.set("limit", String(params.limit));
    if (params.offset !== undefined) query.set("offset", String(params.offset));
    const suffix = query.toString() ? `?${query.toString()}` : "";
    return this.request<PaginatedResponse<GraphFraudRingCandidate>>(
      `${API_V1_PREFIX}/graph/rings${suffix}`,
      { signal },
    );
  }

  getGraphTransactionEvidence(
    txId: string,
    signal?: AbortSignal,
  ): Promise<GraphTransactionEvidenceResponse> {
    return this.request<GraphTransactionEvidenceResponse>(
      `${API_V1_PREFIX}/graph/evidence/${encodeURIComponent(txId)}`,
      { signal },
    );
  }

  getGraphModelComparison(signal?: AbortSignal): Promise<GraphModelComparisonResponse> {
    return this.request<GraphModelComparisonResponse>(`${API_V1_PREFIX}/graph/model-comparison`, {
      signal,
    });
  }

  getGraphBenchmarks(signal?: AbortSignal): Promise<GraphBenchmarksResponse> {
    return this.request<GraphBenchmarksResponse>(`${API_V1_PREFIX}/graph/benchmarks`, { signal });
  }
}

export const apiClient = new ApiClient();
