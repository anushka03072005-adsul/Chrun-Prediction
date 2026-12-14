import { Suspense, lazy, useEffect, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router";

import { api } from "./api/client";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { Spinner } from "./components/ui";
import { useApi } from "./lib/useApi";

// Each page is its own chunk, loaded on first visit.
const OverviewPage = lazy(() => import("./pages/Overview"));
const CustomersPage = lazy(() => import("./pages/Customers"));
const CustomerDetailPage = lazy(() => import("./pages/CustomerDetail"));
const CampaignsPage = lazy(() => import("./pages/Campaigns"));
const AgentPage = lazy(() => import("./pages/Agent"));
const BatchPage = lazy(() => import("./pages/Batch"));

const NAV = [
  { to: "/", label: "Overview", icon: "◧" },
  { to: "/customers", label: "At-risk customers", icon: "☰" },
  { to: "/campaigns", label: "Campaign planner", icon: "◎" },
  { to: "/ask", label: "Ask RetainIQ", icon: "✦" },
  { to: "/batch", label: "Batch scoring", icon: "⇪" },
];

function ThemeToggle() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("theme", dark ? "dark" : "light");
  }, [dark]);
  return (
    <button
      onClick={() => setDark((d) => !d)}
      className="rounded-md border border-line px-2.5 py-1.5 text-xs font-medium text-ink-2 hover:bg-surface-2"
      aria-label={`Switch to ${dark ? "light" : "dark"} theme`}
    >
      {dark ? "☀ Light" : "☾ Dark"}
    </button>
  );
}

function HealthDot() {
  const { data, error } = useApi((s) => api.health(s), []);
  const ok = data?.status === "ok";
  const label = error ? "API unreachable" : !data ? "Checking API" : ok ? "API online" : "API degraded";
  return (
    <span className="flex items-center gap-1.5 text-xs text-ink-2" title={data?.model_version ?? ""}>
      <span
        aria-hidden
        className={`h-2 w-2 rounded-full ${error ? "bg-critical" : !data ? "bg-ink-2" : ok ? "bg-good" : "bg-warning"}`}
      />
      {label}
    </span>
  );
}

export default function App() {
  const [menuOpen, setMenuOpen] = useState(false);
  const location = useLocation();
  return (
    <div className="min-h-screen md:flex">
      <aside
        className={`border-b border-line bg-surface md:sticky md:top-0 md:h-screen md:w-60 md:shrink-0 md:border-r md:border-b-0`}
      >
        <div className="flex items-center justify-between px-4 py-4">
          <div className="flex items-center gap-2">
            <img src="/favicon.svg" alt="" className="h-7 w-7" />
            <div>
              <div className="text-sm font-semibold leading-tight">RetainIQ</div>
              <div className="text-[11px] text-ink-2">Retention decision engine</div>
            </div>
          </div>
          <button
            className="rounded-md border border-line px-2 py-1 text-sm md:hidden"
            onClick={() => setMenuOpen((o) => !o)}
            aria-expanded={menuOpen}
            aria-label="Toggle navigation"
          >
            ☰
          </button>
        </div>
        <nav className={`${menuOpen ? "block" : "hidden"} px-2 pb-3 md:block`}>
          {NAV.map((n) => (
            <NavLink
              key={n.to}
              to={n.to}
              end={n.to === "/"}
              onClick={() => setMenuOpen(false)}
              className={({ isActive }) =>
                `mb-0.5 flex items-center gap-2.5 rounded-md px-3 py-2 text-sm ${
                  isActive
                    ? "bg-accent/10 font-medium text-accent"
                    : "text-ink-2 hover:bg-surface-2 hover:text-ink"
                }`
              }
            >
              <span aria-hidden className="w-4 text-center">
                {n.icon}
              </span>
              {n.label}
            </NavLink>
          ))}
        </nav>
        <div className={`${menuOpen ? "flex" : "hidden"} items-center justify-between gap-2 px-4 pb-4 md:absolute md:bottom-0 md:flex md:w-60`}>
          <HealthDot />
          <ThemeToggle />
        </div>
      </aside>
      <main className="min-w-0 flex-1 px-4 py-6 sm:px-6 lg:px-8">
        <ErrorBoundary key={location.pathname}>
        <Suspense fallback={<Spinner label="Loading page" />}>
        <Routes>
          <Route path="/" element={<OverviewPage />} />
          <Route path="/customers" element={<CustomersPage />} />
          <Route path="/customers/:id" element={<CustomerDetailPage />} />
          <Route path="/campaigns" element={<CampaignsPage />} />
          <Route path="/ask" element={<AgentPage />} />
          <Route path="/batch" element={<BatchPage />} />
          <Route
            path="*"
            element={<p className="text-sm text-ink-2">Page not found.</p>}
          />
        </Routes>
        </Suspense>
        </ErrorBoundary>
      </main>
    </div>
  );
}
