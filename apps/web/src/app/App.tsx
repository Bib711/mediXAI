import { Link, Navigate, Outlet, Route, Routes, useLocation } from "react-router-dom";
import { ShieldAlert } from "lucide-react";
import { AppLayout } from "../layouts/AppLayout";
import { ErrorBoundary } from "../components/common/ErrorBoundary";
import { AuthProvider, useAuth } from "../contexts/AuthContext";
import { LandingPage } from "../pages/LandingPage";
import { LoginPage } from "../pages/LoginPage";
import { DepartmentSetupPage } from "../pages/DepartmentSetupPage";
import { PatientIntakePage } from "../pages/PatientIntakePage";
import { DashboardPage } from "../pages/DashboardPage";
import { SpecialtySelectionPage } from "../pages/SpecialtySelectionPage";
import { PredictionWorkspacePage } from "../pages/PredictionWorkspacePage";
import { PredictionResultsPage } from "../pages/PredictionResultsPage";
import { HistoryPage } from "../pages/HistoryPage";
import { ModelInfoPage } from "../pages/ModelInfoPage";
import { SystemInfoPage } from "../pages/SystemInfoPage";
import { AdminPage } from "../pages/AdminPage";

function RequireDoctorWorkspace() {
  const {
    isAuthenticated,
    isAdmin,
    isAssistant,
    activeDepartment,
    needsDepartmentConfirmation,
    isLoadingSession,
  } = useAuth();
  const location = useLocation();
  if (isLoadingSession) return null;
  if (!isAuthenticated) {
    return <Navigate to="/login?portal=doctor" replace state={{ from: location.pathname }} />;
  }
  if (isAdmin) {
    return (
      <div className="max-w-lg mx-auto surface-card p-6 space-y-3 my-8">
        <div className="flex items-center gap-2.5 text-amber-400">
          <ShieldAlert size={18} />
          <h2 className="text-sm font-semibold text-foreground">
            Admin Governance Account Separated
          </h2>
        </div>
        <p className="text-xs text-muted-foreground leading-relaxed">
          Administrator accounts manage clinician provisioning, de-identified reviews, and
          training queues separately from clinical doctor workspaces.
        </p>
        <div className="pt-1">
          <Link to="/admin" className="btn-primary text-xs px-3.5 py-2">
            Open Admin Governance Portal
          </Link>
        </div>
      </div>
    );
  }
  if (isAssistant) {
    return (
      <div
        className="max-w-lg mx-auto surface-card p-6 space-y-3 my-8"
        data-testid="assistant-assessment-blocked"
      >
        <div className="flex items-center gap-2.5 text-amber-400">
          <ShieldAlert size={18} />
          <h2 className="text-sm font-semibold text-foreground">
            Assessments Restricted to Doctors
          </h2>
        </div>
        <p className="text-xs text-muted-foreground leading-relaxed">
          Department assistant accounts handle Patient Intake only and cannot open clinical
          prediction workspaces, assessments, or clinician review pages.
        </p>
        <div className="pt-1">
          <Link
            to={activeDepartment ? `/intake/${activeDepartment}` : "/intake"}
            className="btn-primary text-xs px-3.5 py-2"
          >
            Return to Patient Intake
          </Link>
        </div>
      </div>
    );
  }
  if (needsDepartmentConfirmation) {
    return <Navigate to="/setup-department" replace />;
  }
  return <Outlet />;
}

function RequireAssistantIntake() {
  const {
    isAuthenticated,
    isAdmin,
    isAssistant,
    activeDepartment,
    isLoadingSession,
  } = useAuth();
  const location = useLocation();
  if (isLoadingSession) return null;
  if (!isAuthenticated) {
    return <Navigate to="/login?portal=doctor" replace state={{ from: location.pathname }} />;
  }
  if (!isAssistant) {
    return (
      <Navigate
        to={isAdmin ? "/admin" : activeDepartment ? `/predict/${activeDepartment}` : "/dashboard"}
        replace
      />
    );
  }
  return <Outlet />;
}

function RequireAdmin() {
  const { isAuthenticated, isAdmin, isAssistant, activeDepartment, isLoadingSession } = useAuth();
  const location = useLocation();
  if (isLoadingSession) return null;
  if (!isAuthenticated) {
    return <Navigate to="/login?portal=admin" replace state={{ from: location.pathname }} />;
  }
  if (!isAdmin) {
    return (
      <div className="max-w-lg mx-auto surface-card p-6 space-y-3 my-8">
        <div className="flex items-center gap-2.5 text-red-400">
          <ShieldAlert size={18} />
          <h2 className="text-sm font-semibold text-foreground">
            Administrator Access Required
          </h2>
        </div>
        <p className="text-xs text-muted-foreground leading-relaxed">
          Clinical staff and assistant accounts cannot access Administrator governance, account
          provisioning, or platform audit logs.
        </p>
        <div className="pt-1">
          <Link
            to={isAssistant ? (activeDepartment ? `/intake/${activeDepartment}` : "/intake") : "/predict"}
            className="btn-secondary text-xs px-3.5 py-2"
          >
            {isAssistant ? "Return to Patient Intake" : "Return to Clinical Workspace"}
          </Link>
        </div>
      </div>
    );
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
          <Route path="/setup-department" element={<DepartmentSetupPage />} />
          <Route element={<AppLayout />}>
            <Route path="/models" element={<ModelInfoPage />} />
            <Route path="/models/:specialty" element={<ModelInfoPage />} />
            <Route path="/system" element={<SystemInfoPage />} />

            <Route element={<RequireAssistantIntake />}>
              <Route path="/intake" element={<PatientIntakePage />} />
              <Route path="/intake/:specialty" element={<PatientIntakePage />} />
            </Route>

            <Route element={<RequireDoctorWorkspace />}>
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
