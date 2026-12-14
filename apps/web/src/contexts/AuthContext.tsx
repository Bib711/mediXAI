import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { getCurrentUserProfile, login as apiLogin, register as apiRegister } from "../api/client";
import {
  clearStoredReviewerSession,
  getStoredReviewerSession,
  setStoredReviewerSession,
} from "../api/pulmonologyReview";
import type { RegisterRequest, UserData } from "../api/types";

interface AuthContextValue {
  user: UserData | null;
  token: string | null;
  isAuthenticated: boolean;
  isAdmin: boolean;
  isDoctor: boolean;
  isLoadingSession: boolean;
  login: (email: string, password: string) => Promise<UserData>;
  registerAndLogin: (body: RegisterRequest) => Promise<UserData>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue>({
  user: null,
  token: null,
  isAuthenticated: false,
  isAdmin: false,
  isDoctor: false,
  isLoadingSession: false,
  login: async () => {
    throw new Error("AuthProvider not mounted");
  },
  registerAndLogin: async () => {
    throw new Error("AuthProvider not mounted");
  },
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
      is_active: true,
    },
  };
}

export function AuthProvider({ children }: { children: ReactNode }) {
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
          setStoredReviewerSession({
            token,
            user: {
              user_id: fresh.user_id,
              name: fresh.name,
              email: fresh.email,
              role: fresh.role,
            },
          });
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

  const login = useCallback(async (email: string, password: string): Promise<UserData> => {
    const res = await apiLogin({ email: email.trim(), password });
    const nextUser = res.data.user;
    const nextToken = res.data.token;
    setStoredReviewerSession({
      token: nextToken,
      user: {
        user_id: nextUser.user_id,
        name: nextUser.name,
        email: nextUser.email,
        role: nextUser.role,
      },
    });
    setToken(nextToken);
    setUser(nextUser);
    return nextUser;
  }, []);

  const registerAndLogin = useCallback(
    async (body: RegisterRequest): Promise<UserData> => {
      await apiRegister(body);
      return login(body.email, body.password);
    },
    [login]
  );

  const logout = useCallback(() => {
    clearStoredReviewerSession(true);
    setToken(null);
    setUser(null);
  }, []);

  const role = user?.role ?? "";

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        isAuthenticated: Boolean(user && token),
        isAdmin: role === "admin",
        isDoctor: role === "doctor" || role === "clinician",
        isLoadingSession,
        login,
        registerAndLogin,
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
