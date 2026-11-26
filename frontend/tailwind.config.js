/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          950: "#07111F",
          900: "#0B1728",
          800: "#101F33",
          700: "#172B45",
        },
        accent: {
          cyan: "#22D3EE",
          sky: "#38BDF8",
        },
      },
      fontFamily: {
        sans: ["Inter", "Manrope", "system-ui", "-apple-system", "sans-serif"],
      },
    },
  },
  plugins: [],
};
