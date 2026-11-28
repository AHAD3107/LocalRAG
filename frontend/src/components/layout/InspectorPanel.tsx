import { useState } from 'react'
import {
  Braces,
  PanelRightClose,
  PanelRightOpen,
  TextSearch,
  FileText,
  Copy,
  Check,
  ExternalLink,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { cn } from '@/lib/utils'
import { useRetrieval } from '@/context/RetrievalContext'

const tabs = [
  { id: 'sources', label: 'Sources' },
  { id: 'chunks', label: 'Retrieved chunks' },
  { id: 'context', label: 'Context' },
] as const

type TabId = (typeof tabs)[number]['id']

export function InspectorPanel({ collapsed, onToggle }: { collapsed: boolean; onToggle: () => void }) {
  const [activeTab, setActiveTab] = useState<TabId>('sources')
  const [copied, setCopied] = useState(false)
  const { evidence } = useRetrieval()

  const sources = evidence?.sources || []
  const hasEvidence = sources.length > 0

  const assembledContext = sources
    .map((src, i) => `[Source ${i + 1}: ${src.filename}, page ${src.page}]\n${src.text}`)
    .join('\n\n')

  const handleCopyContext = async () => {
    if (!assembledContext) return
    try {
      await navigator.clipboard.writeText(assembledContext)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch {
      // ignore
    }
  }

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
    <aside className="flex w-[340px] xl:w-[380px] shrink-0 flex-col border-l border-[#E2E6ED] bg-white">
      <div className="flex h-[68px] items-center justify-between border-b border-[#E2E6ED] px-4">
        <div className="min-w-0 pr-2">
          <h2 className="text-sm font-semibold text-[#172033]">Retrieval inspector</h2>
          <p className="mt-0.5 truncate text-xs text-[#94A3B8]" title={evidence?.query || 'Evidence for the latest answer'}>
            {evidence?.query ? `Query: ${evidence.query}` : 'Evidence for the latest answer'}
          </p>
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
        {tabs.map((tab) => {
          const count =
            tab.id === 'sources' || tab.id === 'chunks'
              ? sources.length
              : null

          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={cn(
                'flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors',
                activeTab === tab.id
                  ? 'bg-[#EEF3FC] text-[#3156A5]'
                  : 'text-[#64748B] hover:bg-[#F7F8FA] hover:text-[#172033]',
              )}
            >
              <span>{tab.label}</span>
              {count !== null && count > 0 && (
                <span
                  className={cn(
                    'rounded-full px-1.5 py-0.2 text-[10px] font-semibold',
                    activeTab === tab.id
                      ? 'bg-[#3156A5] text-white'
                      : 'bg-[#E2E6ED] text-[#64748B]',
                  )}
                >
                  {count}
                </span>
              )}
            </button>
          )
        })}
      </div>

      <div className="flex-1 overflow-y-auto p-4">
        {/* TAB 1: SOURCES */}
        {activeTab === 'sources' && (
          <div>
            {!hasEvidence ? (
              <div className="py-12 text-center">
                <TextSearch className="mx-auto text-[#CBD5E1]" size={28} />
                <h3 className="mt-3 text-sm font-semibold text-[#172033]">No sources yet</h3>
                <p className="mx-auto mt-1 max-w-[220px] text-xs leading-5 text-[#64748B]">
                  Send a question. Verified sources will appear here after retrieval.
                </p>
              </div>
            ) : (
              <div className="space-y-3">
                <div className="flex items-center justify-between text-xs text-[#64748B]">
                  <span className="font-medium text-[#172033]">
                    {sources.length} {sources.length === 1 ? 'Source' : 'Sources'} Cited
                  </span>
                  <span>Ranked by relevance</span>
                </div>

                {sources.map((src, idx) => (
                  <div
                    key={idx}
                    className="rounded-lg border border-[#E2E6ED] bg-white p-3 shadow-xs transition-shadow hover:border-[#CBD5E1]"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-start gap-2 min-w-0">
                        <div className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded bg-[#EEF3FC] text-[#3156A5]">
                          <FileText size={14} />
                        </div>
                        <div className="min-w-0">
                          <p className="truncate text-xs font-semibold text-[#172033]" title={src.filename}>
                            {src.filename}
                          </p>
                          <div className="mt-1 flex flex-wrap items-center gap-1.5">
                            <span className="inline-flex items-center rounded bg-[#F1F5F9] px-1.5 py-0.5 text-[10px] font-medium text-[#475569]">
                              Page {src.page}
                            </span>
                            <span className="inline-flex items-center rounded bg-[#EBF5FB] px-1.5 py-0.5 text-[10px] font-medium text-[#0284C7]">
                              Match: {(src.score * 100).toFixed(1)}%
                            </span>
                          </div>
                        </div>
                      </div>
                      <span className="font-mono text-[11px] font-semibold text-[#94A3B8]">
                        #{idx + 1}
                      </span>
                    </div>

                    {src.text && (
                      <p className="mt-2.5 line-clamp-3 rounded bg-[#F8FAFC] p-2 text-[11px] leading-relaxed text-[#475569] italic border border-[#F1F5F9]">
                        &ldquo;{src.text.trim()}&rdquo;
                      </p>
                    )}

                    <div className="mt-2.5 flex justify-end">
                      <button
                        type="button"
                        onClick={() => setActiveTab('chunks')}
                        className="inline-flex items-center gap-1 text-[11px] font-medium text-[#3156A5] hover:underline"
                      >
                        View passage details
                        <ExternalLink size={11} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* TAB 2: RETRIEVED CHUNKS */}
        {activeTab === 'chunks' && (
          <div>
            {!hasEvidence ? (
              <div className="py-12 text-center">
                <Braces className="mx-auto text-[#CBD5E1]" size={28} />
                <h3 className="mt-3 text-sm font-semibold text-[#172033]">No retrieved chunks</h3>
                <p className="mx-auto mt-1 max-w-[220px] text-xs leading-5 text-[#64748B]">
                  Chunk IDs, scores, metadata, and passages require a completed retrieval.
                </p>
              </div>
            ) : (
              <div className="space-y-3">
                <div className="flex items-center justify-between text-xs text-[#64748B]">
                  <span className="font-medium text-[#172033]">
                    {sources.length} Context Chunks
                  </span>
                  <span>Top-k results</span>
                </div>

                {sources.map((src, idx) => (
                  <div
                    key={idx}
                    className="rounded-lg border border-[#E2E6ED] bg-white p-3 shadow-xs"
                  >
                    <div className="mb-2 flex items-center justify-between border-b border-[#F1F5F9] pb-2">
                      <div className="flex items-center gap-1.5">
                        <span className="flex h-5 w-5 items-center justify-center rounded-full bg-[#EEF3FC] text-[10px] font-bold text-[#3156A5]">
                          {idx + 1}
                        </span>
                        <span className="text-xs font-semibold text-[#172033]">
                          Passage {idx + 1}
                        </span>
                      </div>
                      <span className="font-mono text-[11px] font-medium text-[#0284C7] bg-[#EBF5FB] px-1.5 py-0.5 rounded">
                        Score: {src.score.toFixed(4)}
                      </span>
                    </div>

                    <div className="mb-2 flex items-center gap-1.5 text-[11px] text-[#64748B]">
                      <FileText size={12} className="shrink-0" />
                      <span className="truncate font-medium text-[#334155]">{src.filename}</span>
                      <span>• Page {src.page}</span>
                    </div>

                    <div className="max-h-56 overflow-y-auto rounded-md border border-[#E2E6ED] bg-[#F7F8FA] p-2.5 font-mono text-[11px] leading-relaxed text-[#334155] whitespace-pre-wrap select-text">
                      {src.text}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* TAB 3: CONTEXT */}
        {activeTab === 'context' && (
          <div>
            {!hasEvidence ? (
              <div className="rounded-lg border border-[#E2E6ED] bg-[#F7F8FA] p-4 text-center">
                <p className="text-xs leading-5 text-[#64748B]">
                  No active context yet. Send a question to inspect the exact prompt reference material fed into the local LLM.
                </p>
              </div>
            ) : (
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <h3 className="text-xs font-semibold text-[#172033]">Assembled Reference Context</h3>
                    <p className="text-[11px] text-[#64748B]">Injected into local model prompt</p>
                  </div>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={handleCopyContext}
                    className="h-7 gap-1 px-2 text-xs"
                  >
                    {copied ? (
                      <>
                        <Check size={12} className="text-green-600" />
                        <span className="text-green-600">Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy size={12} />
                        <span>Copy</span>
                      </>
                    )}
                  </Button>
                </div>

                <div className="max-h-[calc(100vh-220px)] overflow-y-auto rounded-lg border border-[#E2E6ED] bg-[#F7F8FA] p-3 font-mono text-[11px] leading-relaxed text-[#334155] whitespace-pre-wrap select-text">
                  {assembledContext}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  )
}
