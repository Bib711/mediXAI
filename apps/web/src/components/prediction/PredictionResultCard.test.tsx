import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ThemeProvider } from "../../contexts/ThemeContext";
import { PredictionResultCard } from "./PredictionResultCard";
import type { PredictionData } from "../../api/types";

describe("PredictionResultCard", () => {
  it("labels probability honestly and displays low-probability alert + clinical disclaimer", () => {
    const prediction: PredictionData = {
      label: "Heart Disease Detected",
      prediction_class: 1,
      probabilities: { no_disease: 0.42, disease: 0.58 },
      probability_display: 0.58,
      low_confidence_flag: true,
      flag_threshold: 0.65,
    };

    render(
      <ThemeProvider>
        <PredictionResultCard
          prediction={prediction}
          specialty="cardiology"
          modelVersion="1.0.0"
        />
      </ThemeProvider>
    );

    expect(screen.getByText("Heart Disease Detected")).toBeInTheDocument();
    expect(screen.getByText("Predicted Probability")).toBeInTheDocument();
    expect(screen.getByText("Low-Probability Flag Triggered")).toBeInTheDocument();
    expect(screen.getByText(/Experimental clinical decision support/i)).toBeInTheDocument();
  });

  it("scales pulmonology finding bars proportionally and normalizes legacy 0..100 values below 100%", () => {
    const prediction: PredictionData = {
      label: "Pulmonary Fibrosis (Elevated Score)",
      prediction_class: 1,
      probabilities: {
        "Pulmonary Fibrosis": 23.2,
        "Lung Mass": 21.1,
        "Emphysema Pattern": 0.092,
        "Lung Nodule": 0.071,
        Cardiomegaly: 0.07,
      },
      probability_display: 23.18,
      low_confidence_flag: false,
      flag_threshold: 0.2,
    };

    render(
      <ThemeProvider>
        <PredictionResultCard
          prediction={prediction}
          specialty="pulmonology"
          modelVersion="joint15-tbx11k-tb-only"
        />
      </ThemeProvider>
    );

    expect(screen.getByText("Top Finding Scores (Calibrated)")).toBeInTheDocument();
    expect(screen.getByText("Top Finding Score")).toBeInTheDocument();
    expect(screen.getAllByText("23.2%")).toHaveLength(2);
    expect(screen.getByText("21.1%")).toBeInTheDocument();
    expect(screen.getByText("9.2%")).toBeInTheDocument();
    expect(screen.getByText("7.1%")).toBeInTheDocument();
    expect(screen.getByText("7.0%")).toBeInTheDocument();

    expect(screen.queryByText("2320.0%")).not.toBeInTheDocument();
    expect(screen.getByTestId("prob-bar-Pulmonary Fibrosis")).toHaveStyle({ width: "23.2%" });
    expect(screen.getByTestId("prob-bar-Cardiomegaly")).toHaveStyle({ width: "7%" });
  });
});
