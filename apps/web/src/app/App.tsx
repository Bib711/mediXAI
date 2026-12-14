import { Navigate, Outlet, Route, Routes, useLocation } from "react-router-dom";
import { AppLayout } from "../layouts/AppLayout";
import { ErrorBoundary } from "../components/common/ErrorBoundary";
import { AuthProvider, useAuth } from "../contexts/AuthContext";
import { LandingPage } from "../pages/LandingPage";
import { LoginPage } from "../pages/LoginPage";
import { DashboardPage } from "../pages/DashboardPage";
import { SpecialtySelectionPage } from "../pages/SpecialtySelectionPage";
import { PredictionWorkspacePage } from "../pages/PredictionWorkspacePage";
import { PredictionResultsPage } from "../pages/PredictionResultsPage";
import { HistoryPage } from "../pages/HistoryPage";
import { ModelInfoPage } from "../pages/ModelInfoPage";
import { SystemInfoPage } from "../pages/SystemInfoPage";
import { AdminPage } from "../pages/AdminPage";

function RequireAuth() {
  const { isAuthenticated, isLoadingSession } = useAuth();
  const location = useLocation();
  if (isLoadingSession) return null;
  if (!isAuthenticated) {
    return <Navigate to="/login?portal=doctor" replace state={{ from: location.pathname }} />;
  }
  return <Outlet />;
}

function RequireAdmin() {
  const { isAuthenticated, isAdmin, isLoadingSession } = useAuth();
  const location = useLocation();
  if (isLoadingSession) return null;
  if (!isAuthenticated) {
    return <Navigate to="/login?portal=admin" replace state={{ from: location.pathname }} />;
  }
  if (!isAdmin) {
    return <Navigate to="/dashboard" replace />;
  }
  return <Outlet />;
}

export default function App() {
  return (
    <ErrorBoundary>
      <AuthProvider>
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route path="/login" element={<LoginPage />} />
          <Route element={<AppLayout />}>
            <Route path="/models" element={<ModelInfoPage />} />
            <Route path="/models/:specialty" element={<ModelInfoPage />} />
            <Route path="/system" element={<SystemInfoPage />} />

            <Route element={<RequireAuth />}>
              <Route path="/dashboard" element={<DashboardPage />} />
              <Route path="/specialties" element={<SpecialtySelectionPage />} />
              <Route path="/predict" element={<PredictionWorkspacePage />} />
              <Route path="/predict/:specialty" element={<PredictionWorkspacePage />} />
              <Route path="/workspace" element={<Navigate to="/predict" replace />} />
              <Route path="/results/:assessmentId" element={<PredictionResultsPage />} />
              <Route path="/history" element={<HistoryPage />} />
            </Route>

            <Route element={<RequireAdmin />}>
              <Route path="/admin" element={<AdminPage />} />
            </Route>

            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </AuthProvider>
    </ErrorBoundary>
  );
}
