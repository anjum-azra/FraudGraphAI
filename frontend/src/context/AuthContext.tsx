import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import { apiClient } from "../api/client";
import type { UserProfile } from "../types/api";

interface AuthContextValue {
  user: UserProfile | null;
  isAuthenticated: boolean;
  isInitializing: boolean;
  sessionNotice: string | null;
  backendReachable: boolean;
  login: (username: string, password: string) => Promise<UserProfile>;
  logout: () => Promise<void>;
  clearSessionNotice: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const [user, setUser] = useState<UserProfile | null>(null);
  const [isInitializing, setIsInitializing] = useState<boolean>(true);
  const [sessionNotice, setSessionNotice] = useState<string | null>(null);
  const [backendReachable, setBackendReachable] = useState<boolean>(true);

  useEffect(() => {
    apiClient.setSessionCallbacks({
      onTokenRefreshed: (tokenData) => {
        setUser(tokenData.user);
      },
      onSessionExpired: () => {
        setUser(null);
        apiClient.setTokens(null, null);
        queryClient.clear();
        setSessionNotice("Your session expired. Please sign in again.");
      },
      onNetworkStatusChange: (connected) => {
        setBackendReachable(connected);
      },
    });
  }, [queryClient]);

  useEffect(() => {
    let cancelled = false;
    async function bootstrapSession() {
      if (!apiClient.hasCsrfCookie()) {
        if (!cancelled) setIsInitializing(false);
        return;
      }
      const refreshed = await apiClient.refreshAccessToken();
      if (!cancelled) {
        if (refreshed) {
          setUser(refreshed.user);
        }
        setIsInitializing(false);
      }
    }
    void bootstrapSession();
    return () => {
      cancelled = true;
    };
  }, []);

  const login = useCallback(async (username: string, password: string): Promise<UserProfile> => {
    setSessionNotice(null);
    const data = await apiClient.login(username, password);
    setUser(data.user);
    return data.user;
  }, []);

  const logout = useCallback(async (): Promise<void> => {
    try {
      await apiClient.logout();
    } finally {
      setUser(null);
      queryClient.clear();
    }
  }, [queryClient]);

  const clearSessionNotice = useCallback(() => {
    setSessionNotice(null);
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      isAuthenticated: Boolean(user),
      isInitializing,
      sessionNotice,
      backendReachable,
      login,
      logout,
      clearSessionNotice,
    }),
    [user, isInitializing, sessionNotice, backendReachable, login, logout, clearSessionNotice],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return ctx;
}
