import { useState, useEffect } from 'react'
import { Outlet, useLocation } from 'react-router-dom'
import { Sidebar } from './Sidebar'
import { InspectorPanel } from './InspectorPanel'
import { CommandPalette } from '@/components/common/CommandPalette'

export function AppShell() {
  const location = useLocation()
  const isChat = location.pathname === '/'
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [inspectorCollapsed, setInspectorCollapsed] = useState(!isChat)
  const [isCommandOpen, setIsCommandOpen] = useState(false)

  // Global Ctrl+K / Cmd+K listener
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setIsCommandOpen((prev) => !prev)
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault()
        setSidebarCollapsed((prev) => !prev)
      }
    }

    const handleCustomOpen = () => setIsCommandOpen(true)

    window.addEventListener('keydown', handleKeyDown)
    window.addEventListener('open-command-palette', handleCustomOpen)
    return () => {
      window.removeEventListener('keydown', handleKeyDown)
      window.removeEventListener('open-command-palette', handleCustomOpen)
    }
  }, [])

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
        onOpenCommandPalette={() => setIsCommandOpen(true)}
      />
      <main className="min-w-0 flex-1 h-full overflow-hidden flex flex-col bg-white">
        <Outlet />
      </main>
      <InspectorPanel
        collapsed={inspectorCollapsed}
        onToggle={() => setInspectorCollapsed((value) => !value)}
      />

      {/* Global Dynamic Command Palette */}
      <CommandPalette
        isOpen={isCommandOpen}
        onClose={() => setIsCommandOpen(false)}
      />
    </div>
  )
}
