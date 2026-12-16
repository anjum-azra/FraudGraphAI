export type UserRole =
  | "admin"
  | "lead_investigator"
  | "analyst"
  | "ml_engineer"
  | "auditor";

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
