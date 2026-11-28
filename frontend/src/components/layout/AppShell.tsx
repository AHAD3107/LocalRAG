import { useState, useEffect } from 'react'
import { Outlet, useLocation } from 'react-router-dom'
import { Sidebar } from './Sidebar'
import { InspectorPanel } from './InspectorPanel'

export function AppShell() {
  const location = useLocation()
  const isChat = location.pathname === '/'
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [inspectorCollapsed, setInspectorCollapsed] = useState(!isChat)

  // Automatically collapse inspector when navigating away from Chat so other workspaces have full width
  useEffect(() => {
    if (!isChat) {
      setInspectorCollapsed(true)
    }
  }, [location.pathname, isChat])

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#F7F8FA] antialiased">
      <Sidebar
        collapsed={sidebarCollapsed}
        onToggle={() => setSidebarCollapsed((value) => !value)}
      />
      <main className="min-w-0 flex-1 h-full overflow-hidden flex flex-col bg-white">
        <Outlet />
      </main>
      <InspectorPanel
        collapsed={inspectorCollapsed}
        onToggle={() => setInspectorCollapsed((value) => !value)}
      />
    </div>
  )
}
