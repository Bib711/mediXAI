import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  confirmDepartment as apiConfirmDepartment,
  getCurrentUserProfile,
  login as apiLogin,
} from "../api/client";
import {
  clearStoredReviewerSession,
  getStoredReviewerSession,
  setStoredReviewerSession,
} from "../api/pulmonologyReview";
import type { UserData } from "../api/types";

interface AuthContextValue {
  user: UserData | null;
  token: string | null;
  isAuthenticated: boolean;
  isAdmin: boolean;
  isDoctor: boolean;
  isAssistant: boolean;
  activeDepartment: string | null;
  authorizedDepartments: string[];
  needsDepartmentConfirmation: boolean;
  isLoadingSession: boolean;
  login: (email: string, password: string) => Promise<UserData>;
  confirmDepartment: (department: string) => Promise<UserData>;
  refreshProfile: () => Promise<UserData | null>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue>({
  user: null,
  token: null,
  isAuthenticated: false,
  isAdmin: false,
  isDoctor: false,
  isAssistant: false,
  activeDepartment: null,
  authorizedDepartments: [],
  needsDepartmentConfirmation: false,
  isLoadingSession: false,
  login: async () => {
    throw new Error("AuthProvider not mounted");
  },
  confirmDepartment: async () => {
    throw new Error("AuthProvider not mounted");
  },
  refreshProfile: async () => null,
  logout: () => undefined,
});

function readInitialAuth(): { user: UserData | null; token: string | null } {
  const stored = getStoredReviewerSession();
  if (!stored) return { user: null, token: null };
  return {
    token: stored.token,
    user: {
      user_id: stored.user.user_id,
      name: stored.user.name,
      email: stored.user.email ?? "",
      role: stored.user.role,
      department: stored.user.department ?? null,
      authorized_departments: stored.user.authorized_departments ?? null,
      department_confirmed: stored.user.department_confirmed ?? true,
      registration_number: stored.user.registration_number ?? null,
      is_active: true,
    },
  };
}

function persistSessionUser(token: string, u: UserData): void {
  setStoredReviewerSession({
    token,
    user: {
      user_id: u.user_id,
      name: u.name,
      email: u.email,
      role: u.role,
      department: u.department ?? null,
      authorized_departments: u.authorized_departments ?? null,
      department_confirmed: u.department_confirmed ?? true,
      registration_number: u.registration_number ?? null,
    },
  });
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const initial = readInitialAuth();
  const [user, setUser] = useState<UserData | null>(initial.user);
  const [token, setToken] = useState<string | null>(initial.token);
  const [isLoadingSession, setIsLoadingSession] = useState<boolean>(Boolean(initial.token));

  useEffect(() => {
    if (!token) {
      setIsLoadingSession(false);
      return;
    }
    let cancelled = false;
    getCurrentUserProfile()
      .then((res) => {
        if (!cancelled) {
          const fresh = res.data;
          setUser(fresh);
          persistSessionUser(token, fresh);
        }
      })
      .catch(() => {
        if (!cancelled) {
          clearStoredReviewerSession(false);
          setUser(null);
          setToken(null);
        }
      })
      .finally(() => {
        if (!cancelled) setIsLoadingSession(false);
      });

    return () => {
      cancelled = true;
    };
  }, [token]);

  useEffect(() => {
    const handleUnauthorized = () => {
      clearStoredReviewerSession(false);
      setToken(null);
      setUser(null);
      queryClient.clear();
    };
    window.addEventListener("medixai:unauthorized", handleUnauthorized);
    return () => window.removeEventListener("medixai:unauthorized", handleUnauthorized);
  }, [queryClient]);

  const login = useCallback(
    async (email: string, password: string): Promise<UserData> => {
      const res = await apiLogin({ email: email.trim(), password });
      const nextUser = res.data.user;
      const nextToken = res.data.token;
      persistSessionUser(nextToken, nextUser);
      setToken(nextToken);
      setUser(nextUser);
      queryClient.clear();
      return nextUser;
    },
    [queryClient]
  );

  const confirmDepartment = useCallback(
    async (department: string): Promise<UserData> => {
      const res = await apiConfirmDepartment({ department });
      const updatedUser = res.data;
      if (token) {
        persistSessionUser(token, updatedUser);
      }
      setUser(updatedUser);
      queryClient.clear();
      return updatedUser;
    },
    [token, queryClient]
  );

  const refreshProfile = useCallback(async (): Promise<UserData | null> => {
    if (!token) return null;
    try {
      const res = await getCurrentUserProfile();
      const fresh = res.data;
      persistSessionUser(token, fresh);
      setUser(fresh);
      return fresh;
    } catch {
      return null;
    }
  }, [token]);

  const logout = useCallback(() => {
    clearStoredReviewerSession(true);
    setToken(null);
    setUser(null);
    queryClient.clear();
  }, [queryClient]);

  const role = user?.role ?? "";
  const isDoctor = role === "doctor" || role === "clinician";
  const isAssistant = role === "assistant";
  const activeDepartment =
    (isDoctor || isAssistant) && user?.department
      ? user.department.trim().toLowerCase()
      : null;
  const authorizedDepartments =
    isDoctor || isAssistant
      ? user?.authorized_departments && user.authorized_departments.length > 0
        ? user.authorized_departments.map((d) => d.trim().toLowerCase())
        : activeDepartment
        ? [activeDepartment]
        : []
      : [];
  const needsDepartmentConfirmation = Boolean(
    user && token && isDoctor && user.department_confirmed === false
  );

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        isAuthenticated: Boolean(user && token),
        isAdmin: role === "admin",
        isDoctor,
        isAssistant,
        activeDepartment,
        authorizedDepartments,
        needsDepartmentConfirmation,
        isLoadingSession,
        login,
        confirmDepartment,
        refreshProfile,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  return useContext(AuthContext);
}
