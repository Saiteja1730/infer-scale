/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: {
          950: '#07080a',
          900: '#0b0d11',
          850: '#0f1217',
          800: '#141821',
          700: '#1b212b',
          600: '#242c38',
        },
        line: '#1e242e',
        accent: {
          DEFAULT: '#38bdf8',
          soft: '#0ea5e9',
          dim: 'rgba(56,189,248,0.12)',
        },
        mint: '#34d399',
        amber: '#fbbf24',
        rose: '#fb7185',
      },
      fontFamily: {
        sans: [
          'Inter',
          'ui-sans-serif',
          'system-ui',
          '-apple-system',
          'Segoe UI',
          'Roboto',
          'Helvetica Neue',
          'Arial',
          'sans-serif',
        ],
        mono: ['ui-monospace', 'SFMono-Regular', 'Menlo', 'Consolas', 'monospace'],
      },
      boxShadow: {
        card: '0 1px 0 0 rgba(255,255,255,0.03) inset, 0 12px 32px -24px rgba(0,0,0,0.9)',
      },
    },
  },
  plugins: [],
}
