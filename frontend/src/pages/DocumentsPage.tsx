import { useQuery } from '@tanstack/react-query'
import { FileText, Plus, RefreshCw, Trash2 } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { getDocuments } from '@/lib/api-client'
import { MainHeader } from '@/components/layout/MainHeader'
import { EmptyState } from '@/components/common/EmptyState'
import { Button } from '@/components/ui/Button'

export function DocumentsPage() {
  const { id } = useParams()
  const documents = useQuery({
    queryKey: ['documents'],
    queryFn: getDocuments,
  })

  const selected = id
    ? documents.data?.find((document) => document.document_id === id)
    : undefined

  return (
    <div className="flex h-full flex-col bg-white">
      <MainHeader
        title={selected ? selected.filename : 'Document library'}
        subtitle={selected ? `${selected.chunks} indexed chunks` : 'Upload and manage source PDFs'}
        action={
          <div className="flex items-center gap-2">
            <Button
              variant="ghost"
              size="icon"
              onClick={() => documents.refetch()}
              aria-label="Refresh documents"
            >
              <RefreshCw size={17} />
            </Button>
            <Button variant="primary" size="sm" disabled title="PDF upload will be available in Phase 2">
              <Plus size={16} />
              Add PDF
            </Button>
          </div>
        }
      />

      <div className="flex-1 overflow-y-auto p-6">
        {selected && (
          <div className="mb-5 rounded-xl border border-[#E2E6ED] p-5">
            <div className="flex items-start gap-3">
              <div className="grid h-10 w-10 place-items-center rounded-lg bg-[#EEF3FC] text-[#3156A5]">
                <FileText size={19} />
              </div>
              <div>
                <h2 className="text-sm font-semibold text-[#172033]">{selected.filename}</h2>
                <p className="mt-1 font-mono text-xs text-[#94A3B8]">{selected.document_id}</p>
              </div>
            </div>
          </div>
        )}

        {documents.isLoading && (
          <div className="py-12 text-center text-sm text-[#94A3B8]">Loading indexed documents...</div>
        )}

        {documents.isError && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
            {documents.error instanceof Error ? documents.error.message : 'Could not load documents'}
          </div>
        )}

        {documents.isSuccess && documents.data.length === 0 && (
          <EmptyState
            icon={<FileText size={20} />}
            title="No documents indexed"
            description="Upload a PDF to create searchable chunks and enable grounded answers."
          />
        )}

        {documents.isSuccess && documents.data.length > 0 && !id && (
          <div className="overflow-hidden rounded-xl border border-[#E2E6ED]">
            <table className="w-full border-collapse text-left">
              <thead className="bg-[#F7F8FA] text-xs text-[#64748B]">
                <tr>
                  <th className="px-4 py-3 font-medium">Document</th>
                  <th className="px-4 py-3 font-medium">Indexed chunks</th>
                  <th className="w-12 px-4 py-3" />
                </tr>
              </thead>
              <tbody>
                {documents.data.map((document) => (
                  <tr key={document.document_id} className="border-t border-[#E2E6ED]">
                    <td className="px-4 py-3">
                      <Link
                        to={`/documents/${document.document_id}`}
                        className="flex items-center gap-2 text-sm font-medium text-[#172033] hover:text-[#3156A5]"
                      >
                        <FileText size={16} className="text-[#94A3B8]" />
                        {document.filename}
                      </Link>
                    </td>
                    <td className="px-4 py-3 text-sm text-[#64748B]">{document.chunks}</td>
                    <td className="px-4 py-3">
                      <Button variant="ghost" size="icon" aria-label={`Delete ${document.filename}`} disabled>
                        <Trash2 size={16} />
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
