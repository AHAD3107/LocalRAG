import { useState } from 'react'
import { Braces, PanelRightClose, PanelRightOpen, TextSearch } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { cn } from '@/lib/utils'

const tabs = [
  { id: 'sources', label: 'Sources' },
  { id: 'chunks', label: 'Retrieved chunks' },
  { id: 'context', label: 'Context' },
] as const

type TabId = (typeof tabs)[number]['id']

export function InspectorPanel({ collapsed, onToggle }: { collapsed: boolean; onToggle: () => void }) {
  const [activeTab, setActiveTab] = useState<TabId>('sources')

  if (collapsed) {
    return (
      <aside className="flex w-[52px] shrink-0 items-start justify-center border-l border-[#E2E6ED] bg-white py-4">
        <Button
          variant="ghost"
          size="icon"
          onClick={onToggle}
          aria-label="Open retrieval inspector"
          title="Open retrieval inspector"
        >
          <PanelRightOpen size={18} />
        </Button>
      </aside>
    )
  }

  return (
    <aside className="flex w-[320px] shrink-0 flex-col border-l border-[#E2E6ED] bg-white">
      <div className="flex h-[68px] items-center justify-between border-b border-[#E2E6ED] px-4">
        <div>
          <h2 className="text-sm font-semibold text-[#172033]">Retrieval inspector</h2>
          <p className="mt-0.5 text-xs text-[#94A3B8]">Evidence for the latest answer</p>
        </div>
        <Button
          variant="ghost"
          size="icon"
          onClick={onToggle}
          aria-label="Collapse retrieval inspector"
        >
          <PanelRightClose size={18} />
        </Button>
      </div>

      <div className="flex gap-1 border-b border-[#E2E6ED] px-3 py-2">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => setActiveTab(tab.id)}
            className={cn(
              'rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors',
              activeTab === tab.id
                ? 'bg-[#EEF3FC] text-[#3156A5]'
                : 'text-[#64748B] hover:bg-[#F7F8FA] hover:text-[#172033]',
            )}
          >
            {tab.label}
          </button>
        ))}
      </div>

      <div className="flex-1 overflow-y-auto p-4">
        {activeTab === 'sources' && (
          <div className="py-12 text-center">
            <TextSearch className="mx-auto text-[#CBD5E1]" size={28} />
            <h3 className="mt-3 text-sm font-semibold text-[#172033]">No sources yet</h3>
            <p className="mx-auto mt-1 max-w-[220px] text-xs leading-5 text-[#64748B]">
              Send a question. Verified sources will appear here after retrieval.
            </p>
          </div>
        )}
        {activeTab === 'chunks' && (
          <div className="py-12 text-center">
            <Braces className="mx-auto text-[#CBD5E1]" size={28} />
            <h3 className="mt-3 text-sm font-semibold text-[#172033]">No retrieved chunks</h3>
            <p className="mx-auto mt-1 max-w-[220px] text-xs leading-5 text-[#64748B]">
              Chunk IDs, scores, metadata, and passages require a completed retrieval.
            </p>
          </div>
        )}
        {activeTab === 'context' && (
          <div className="rounded-lg border border-[#E2E6ED] bg-[#F7F8FA] p-3">
            <p className="text-xs leading-5 text-[#64748B]">
              The constructed LLM context is not exposed by the current backend.
            </p>
          </div>
        )}
      </div>
    </aside>
  )
}
