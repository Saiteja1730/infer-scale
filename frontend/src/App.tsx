import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { AuthProvider, useAuth } from './lib/auth'
import { Benchmarks } from './pages/Benchmarks'
import { CacheAnalytics } from './pages/CacheAnalytics'
import { Evaluation } from './pages/Evaluation'
import { Laboratory } from './pages/Laboratory'
import { Login } from './pages/Login'
import { ModelRouter } from './pages/ModelRouter'
import { Overview } from './pages/Overview'
import { Playground } from './pages/Playground'
import { Scheduler } from './pages/Scheduler'

function Protected({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth()
  if (loading) {
    return (
      <div className="flex h-screen items-center justify-center text-sm text-slate-500">
        Loading session…
      </div>
    )
  }
  if (!user) return <Navigate to="/login" replace />
  return <>{children}</>
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route
            element={
              <Protected>
                <Layout />
              </Protected>
            }
          >
            <Route index element={<Overview />} />
            <Route path="/playground" element={<Playground />} />
            <Route path="/cache" element={<CacheAnalytics />} />
            <Route path="/router" element={<ModelRouter />} />
            <Route path="/scheduler" element={<Scheduler />} />
            <Route path="/benchmarks" element={<Benchmarks />} />
            <Route path="/laboratory" element={<Laboratory />} />
            <Route path="/evaluation" element={<Evaluation />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  )
}
