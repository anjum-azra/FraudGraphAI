import type {
  ApiErrorEnvelope,
  AuditLogEntry,
  PaginatedResponse,
  ReadinessResponse,
  SystemInfoResponse,
  TokenResponse,
  UserCreateInput,
  UserProfile,
  UserUpdateInput,
  WorkspaceSummaryResponse,
} from "../types/api";

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000"
).replace(/\/+$/, "");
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
    return this.request<PaginatedResponse<AuditLogEntry>>(
      `${API_V1_PREFIX}/audit-logs${suffix}`,
      { signal },
    );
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
}

export const apiClient = new ApiClient();
