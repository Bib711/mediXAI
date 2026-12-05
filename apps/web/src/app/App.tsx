import { Navigate, Route, Routes } from "react-router-dom";
import { AppLayout } from "../layouts/AppLayout";
import { ErrorBoundary } from "../components/common/ErrorBoundary";
import { LandingPage } from "../pages/LandingPage";
import { DashboardPage } from "../pages/DashboardPage";
import { SpecialtySelectionPage } from "../pages/SpecialtySelectionPage";
import { PredictionWorkspacePage } from "../pages/PredictionWorkspacePage";
import { PredictionResultsPage } from "../pages/PredictionResultsPage";
import { HistoryPage } from "../pages/HistoryPage";
import { ModelInfoPage } from "../pages/ModelInfoPage";
import { SystemInfoPage } from "../pages/SystemInfoPage";

export default function App() {
  return (
    <ErrorBoundary>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route element={<AppLayout />}>
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/specialties" element={<SpecialtySelectionPage />} />
          <Route path="/predict" element={<PredictionWorkspacePage />} />
          <Route path="/predict/:specialty" element={<PredictionWorkspacePage />} />
          <Route path="/workspace" element={<Navigate to="/predict" replace />} />
          <Route path="/results/:assessmentId" element={<PredictionResultsPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/models" element={<ModelInfoPage />} />
          <Route path="/models/:specialty" element={<ModelInfoPage />} />
          <Route path="/system" element={<SystemInfoPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </ErrorBoundary>
  );
}
