/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        // Core dark palette
        surface: {
          DEFAULT: "#0a0f1a",
          50: "#f0f4f8",
          100: "#d9e2ec",
          200: "#bcccdc",
          300: "#9fb3c8",
          400: "#829ab1",
          500: "#627d98",
          600: "#486581",
          700: "#334e68",
          800: "#1e293b",
          900: "#111827",
          950: "#0a0f1a",
        },
        // Glass card backgrounds
        glass: {
          DEFAULT: "rgba(30, 41, 59, 0.6)",
          light: "rgba(51, 65, 85, 0.4)",
          dark: "rgba(15, 23, 42, 0.8)",
        },
        // Accent - Emerald/Mint
        accent: {
          DEFAULT: "#10b981",
          50: "#ecfdf5",
          100: "#d1fae5",
          200: "#a7f3d0",
          300: "#6ee7b7",
          400: "#34d399",
          500: "#10b981",
          600: "#059669",
          700: "#047857",
          glow: "rgba(16, 185, 129, 0.15)",
        },
        // Specialty colors
        cardiology: { DEFAULT: "#ef4444", glow: "rgba(239, 68, 68, 0.15)" },
        neurology: { DEFAULT: "#a855f7", glow: "rgba(168, 85, 247, 0.15)" },
        pulmonology: { DEFAULT: "#3b82f6", glow: "rgba(59, 130, 246, 0.15)" },
        osteology: { DEFAULT: "#f59e0b", glow: "rgba(245, 158, 11, 0.15)" },
      },
      fontFamily: {
        display: ['"Space Grotesk"', "system-ui", "sans-serif"],
        body: ['"DM Sans"', '"Inter"', "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono"', '"Fira Code"', "monospace"],
      },
      boxShadow: {
        glow: "0 0 40px rgba(16, 185, 129, 0.08)",
        "glow-lg": "0 0 60px rgba(16, 185, 129, 0.12)",
        glass: "0 8px 32px rgba(0, 0, 0, 0.3)",
        card: "0 4px 24px rgba(0, 0, 0, 0.2)",
      },
      backgroundImage: {
        "gradient-radial": "radial-gradient(var(--tw-gradient-stops))",
        "hero-gradient":
          "linear-gradient(135deg, #0a0f1a 0%, #1a1f2e 50%, #0f172a 100%)",
        "accent-gradient":
          "linear-gradient(135deg, #10b981 0%, #34d399 50%, #6ee7b7 100%)",
        "card-gradient":
          "linear-gradient(135deg, rgba(30,41,59,0.8) 0%, rgba(15,23,42,0.6) 100%)",
      },
      borderRadius: {
        xl: "1rem",
        "2xl": "1.25rem",
        "3xl": "1.5rem",
      },
      animation: {
        "pulse-slow": "pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite",
        "spin-slow": "spin 8s linear infinite",
        shimmer: "shimmer 2s ease-in-out infinite",
        "fade-in": "fadeIn 0.5s ease-out",
        "slide-up": "slideUp 0.5s ease-out",
        "gauge-fill": "gaugeFill 1.2s ease-out forwards",
      },
      keyframes: {
        shimmer: {
          "0%, 100%": { opacity: "0.5" },
          "50%": { opacity: "1" },
        },
        fadeIn: {
          "0%": { opacity: "0" },
          "100%": { opacity: "1" },
        },
        slideUp: {
          "0%": { opacity: "0", transform: "translateY(20px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        gaugeFill: {
          "0%": { strokeDashoffset: "251.2" },
        },
      },
    },
  },
  plugins: [require("@tailwindcss/forms")],
};
