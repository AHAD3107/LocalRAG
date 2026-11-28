import { useState, useRef } from 'react'
import { useQuery } from '@tanstack/react-query'
import { FileText, Plus, RefreshCw, Trash2, Loader2, CheckCircle2, AlertCircle } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { getDocuments } from '@/lib/api-client'
import { MainHeader } from '@/components/layout/MainHeader'
import { EmptyState } from '@/components/common/EmptyState'
import { Button } from '@/components/ui/Button'

export function DocumentsPage() {
  const { id } = useParams()
  const fileInputRef = useRef<HTMLInputElement>(null)
  const [isUploading, setIsUploading] = useState(false)
  const [uploadMessage, setUploadMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null)
  const [deletingId, setDeletingId] = useState<string | null>(null)

  const documents = useQuery({
    queryKey: ['documents'],
    queryFn: getDocuments,
  })

  const selected = id
    ? documents.data?.find((document) => document.document_id === id)
    : undefined

  const handleFileSelect = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (!file) return

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setUploadMessage({ type: 'error', text: 'Please select a valid PDF file.' })
      return
    }

    setIsUploading(true)
    setUploadMessage(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}))
        throw new Error(errorData.detail || `Upload failed (HTTP ${response.status})`)
      }

      const data = await response.json()
      setUploadMessage({
        type: 'success',
        text: `Successfully indexed "${data.filename}" (${data.chunks} chunks created).`,
      })
      documents.refetch()
    } catch (error) {
      setUploadMessage({
        type: 'error',
        text: error instanceof Error ? error.message : 'Upload failed. Make sure the backend is running.',
      })
    } finally {
      setIsUploading(false)
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  const handleDelete = async (docId: string, filename: string) => {
    if (!window.confirm(`Are you sure you want to remove "${filename}" from the index?`)) {
      return
    }

    setDeletingId(docId)
    try {
      const response = await fetch(`/api/documents/${docId}`, {
        method: 'DELETE',
      })

      if (!response.ok) {
        throw new Error(`Failed to delete document (HTTP ${response.status})`)
      }

      documents.refetch()
    } catch (error) {
      alert(error instanceof Error ? error.message : 'Failed to delete document.')
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <div className="flex h-full flex-col bg-white">
      <MainHeader
        title={selected ? selected.filename : 'Document library'}
        subtitle={selected ? `${selected.chunks} indexed chunks` : 'Upload and manage source PDFs'}
        action={
          <div className="flex items-center gap-2">
            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileSelect}
              accept=".pdf"
              className="hidden"
            />
            <Button
              variant="ghost"
              size="icon"
              onClick={() => documents.refetch()}
              aria-label="Refresh documents"
              disabled={isUploading}
            >
              <RefreshCw size={17} className={documents.isFetching ? 'animate-spin' : ''} />
            </Button>
            <Button
              variant="primary"
              size="sm"
              onClick={() => fileInputRef.current?.click()}
              disabled={isUploading}
            >
              {isUploading ? (
                <>
                  <Loader2 size={16} className="animate-spin" />
                  Indexing PDF...
                </>
              ) : (
                <>
                  <Plus size={16} />
                  Add PDF
                </>
              )}
            </Button>
          </div>
        }
      />

      <div className="flex-1 overflow-y-auto p-6">
        <div className="mx-auto max-w-6xl space-y-5">
        {uploadMessage && (
          <div
            className={`mb-5 flex items-center justify-between rounded-xl border p-4 text-sm ${
              uploadMessage.type === 'success'
                ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                : 'border-rose-200 bg-rose-50 text-rose-800'
            }`}
          >
            <div className="flex items-center gap-2">
              {uploadMessage.type === 'success' ? (
                <CheckCircle2 size={18} className="text-emerald-600" />
              ) : (
                <AlertCircle size={18} className="text-rose-600" />
              )}
              <span>{uploadMessage.text}</span>
            </div>
            <button
              onClick={() => setUploadMessage(null)}
              className="font-semibold opacity-70 hover:opacity-100"
            >
              ✕
            </button>
          </div>
        )}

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
                  <th className="w-16 px-4 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {documents.data.map((document) => (
                  <tr key={document.document_id} className="border-t border-[#E2E6ED] hover:bg-[#F8FAFC]">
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
                    <td className="px-4 py-3 text-right">
                      <Button
                        variant="ghost"
                        size="icon"
                        aria-label={`Delete ${document.filename}`}
                        onClick={() => handleDelete(document.document_id, document.filename)}
                        disabled={deletingId === document.document_id}
                        title="Delete document"
                      >
                        {deletingId === document.document_id ? (
                          <Loader2 size={16} className="animate-spin text-rose-500" />
                        ) : (
                          <Trash2 size={16} className="text-[#94A3B8] hover:text-rose-600" />
                        )}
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
    </div>
  )
}
