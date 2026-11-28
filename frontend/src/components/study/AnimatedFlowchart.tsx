import { useState, useEffect, useRef } from 'react'
import {
  Play,
  Pause,
  RotateCcw,
  SkipForward,
  SkipBack,
  Download,
  Copy,
  Check,
  Sparkles,
  Layers,
  Zap,
  ZoomIn,
  ZoomOut,
  Maximize2,
  Minimize2,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { cn } from '@/lib/utils'

export interface FlowchartNode {
  id: string
  label: string
  description: string
  node_type: 'start' | 'process' | 'decision' | 'milestone' | 'end' | string
  icon?: string
}

export interface FlowchartEdge {
  id: string
  from_node: string
  to_node: string
  label?: string
  condition?: string
}

export interface FlowchartData {
  title: string
  description: string
  nodes: FlowchartNode[]
  edges: FlowchartEdge[]
  mermaid_code?: string
}

interface AnimatedFlowchartProps {
  data: FlowchartData
  onAskTutor?: (question: string) => void
  onGenerateNew?: (topic: string) => void
  isLoading?: boolean
}

export function AnimatedFlowchart({
  data,
  onAskTutor,
  onGenerateNew,
  isLoading = false,
}: AnimatedFlowchartProps) {
  const [activeStep, setActiveStep] = useState<number>(0)
  const [isPlaying, setIsPlaying] = useState<boolean>(false)
  const [playbackSpeed] = useState<number>(2400)
  const [orientation, setOrientation] = useState<'vertical' | 'horizontal'>('vertical')
  const [copiedMermaid, setCopiedMermaid] = useState<boolean>(false)
  const [selectedNode, setSelectedNode] = useState<FlowchartNode | null>(null)
  const [customTopic, setCustomTopic] = useState<string>('')
  const [zoomScale, setZoomScale] = useState<number>(1.0)
  const [isWideView, setIsWideView] = useState<boolean>(false)
  const svgRef = useRef<SVGSVGElement>(null)

  const nodes = data.nodes || []
  const edges = data.edges || []

  const currentStep = Math.min(Math.max(activeStep, 0), Math.max(nodes.length - 1, 0))
  const currentNode = nodes[currentStep] || null

  useEffect(() => {
    if (!isPlaying || nodes.length <= 1) return

    const timer = setInterval(() => {
      setActiveStep((prev) => {
        if (prev >= nodes.length - 1) return 0
        return prev + 1
      })
    }, playbackSpeed)

    return () => clearInterval(timer)
  }, [isPlaying, nodes.length, playbackSpeed])

  useEffect(() => {
    setActiveStep(0)
    setIsPlaying(false)
    if (nodes.length > 0) {
      setSelectedNode(nodes[0])
    }
  }, [data.title, nodes.length])

  const handleCopyMermaid = async () => {
    const code = data.mermaid_code || generateDefaultMermaid(nodes, edges)
    try {
      await navigator.clipboard.writeText(code)
      setCopiedMermaid(true)
      setTimeout(() => setCopiedMermaid(false), 2000)
    } catch {
      // ignore
    }
  }

  const handleDownloadSVG = () => {
    if (!svgRef.current) return
    const svgData = new XMLSerializer().serializeToString(svgRef.current)
    const svgBlob = new Blob([svgData], { type: 'image/svg+xml;charset=utf-8' })
    const svgUrl = URL.createObjectURL(svgBlob)
    const downloadLink = document.createElement('a')
    downloadLink.href = svgUrl
    downloadLink.download = `${data.title.toLowerCase().replace(/[^a-z0-9]+/g, '-')}-diagram.svg`
    document.body.appendChild(downloadLink)
    downloadLink.click()
    document.body.removeChild(downloadLink)
    URL.revokeObjectURL(svgUrl)
  }

  // Large, high-visibility node dimensions
  const nodeWidth = orientation === 'vertical' ? 480 : 340
  const nodeHeight = 126
  const gapY = 76
  const gapX = 90
  const startX = 60
  const startY = 40

  const nodePositions = nodes.map((n, i) => {
    if (orientation === 'vertical') {
      return {
        ...n,
        index: i,
        x: startX,
        y: startY + i * (nodeHeight + gapY),
        width: nodeWidth,
        height: nodeHeight,
      }
    } else {
      return {
        ...n,
        index: i,
        x: startX + i * (nodeWidth + gapX),
        y: startY + 50,
        width: nodeWidth,
        height: nodeHeight,
      }
    }
  })

  const totalWidth =
    orientation === 'vertical'
      ? nodeWidth + startX * 2
      : startX * 2 + nodes.length * nodeWidth + (nodes.length - 1) * gapX
  const totalHeight =
    orientation === 'vertical'
      ? startY * 2 + nodes.length * nodeHeight + (nodes.length - 1) * gapY
      : nodeHeight + startY * 2 + 100

  const getNodeColor = (type: string, isActive: boolean, isPassed: boolean) => {
    if (isActive) {
      return {
        border: 'stroke-[#10B981] stroke-[3.5]',
        bg: 'fill-white',
        text: 'text-emerald-900',
        badge: 'bg-emerald-500 text-white',
      }
    }
    if (isPassed) {
      return {
        border: 'stroke-[#3156A5] stroke-2',
        bg: 'fill-[#F8FAFC]',
        text: 'text-[#172033]',
        badge: 'bg-[#EEF3FC] text-[#3156A5]',
      }
    }
    switch (type) {
      case 'start':
      case 'end':
        return {
          border: 'stroke-[#6366F1] stroke-2',
          bg: 'fill-white',
          text: 'text-[#172033]',
          badge: 'bg-indigo-50 text-indigo-700',
        }
      case 'decision':
        return {
          border: 'stroke-[#F59E0B] stroke-2',
          bg: 'fill-white',
          text: 'text-[#172033]',
          badge: 'bg-amber-50 text-amber-700',
        }
      default:
        return {
          border: 'stroke-[#CBD5E1] stroke-1.5',
          bg: 'fill-white',
          text: 'text-[#172033]',
          badge: 'bg-[#F1F5F9] text-[#475569]',
        }
    }
  }

  return (
    <div className="flex flex-col gap-5">
      <style>{`
        @keyframes flowPulse {
          from { stroke-dashoffset: 28; }
          to { stroke-dashoffset: 0; }
        }
        .flow-animated-edge {
          stroke-dasharray: 8 8;
          animation: flowPulse 1.4s linear infinite;
        }
        .flow-active-edge {
          stroke-dasharray: 6 6;
          animation: flowPulse 0.7s linear infinite;
        }
      `}</style>

      {/* 1. Large Header & AI Concept Generator */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-[#EEF3FC] text-[#3156A5] shadow-xs">
                <Sparkles size={16} />
              </span>
              <h3 className="text-base font-bold text-[#172033]">
                {data.title || 'Interactive Flowchart Studio'}
              </h3>
            </div>
            <p className="mt-1 text-xs text-[#64748B] leading-relaxed">{data.description}</p>
          </div>

          {/* AI Generator Input Bar */}
          <div className="flex items-center gap-2">
            <input
              type="text"
              placeholder="Ask AI to draw any topic (e.g. EIA Process, Machine Learning, Photosynthesis)..."
              value={customTopic}
              onChange={(e) => setCustomTopic(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && customTopic.trim() && onGenerateNew) {
                  onGenerateNew(customTopic.trim())
                }
              }}
              disabled={isLoading}
              className="w-72 sm:w-96 rounded-xl border border-[#E2E6ED] bg-[#F8FAFC] px-3.5 py-2 text-xs text-[#172033] outline-none placeholder:text-[#94A3B8] focus:border-[#3156A5] focus:bg-white transition-all shadow-2xs"
            />
            <Button
              variant="primary"
              size="sm"
              onClick={() => customTopic.trim() && onGenerateNew && onGenerateNew(customTopic.trim())}
              disabled={!customTopic.trim() || isLoading}
              className="h-9 gap-1.5 px-4 text-xs shrink-0 shadow-xs"
            >
              <Zap size={14} />
              <span>{isLoading ? 'Drawing...' : 'Draw Diagram'}</span>
            </Button>
          </div>
        </div>

        {/* Suggestion Chips */}
        <div className="mt-3.5 flex flex-wrap items-center gap-2 border-t border-[#F1F5F9] pt-3 text-xs">
          <span className="text-[11px] font-semibold text-[#94A3B8]">Quick presets:</span>
          {[
            '🌿 EIA 7-Stage Process',
            '🔍 Screening & Clearance Flow',
            '📢 Public Hearing & Review',
            '⚖️ Baseline Data & Mitigation',
          ].map((preset) => (
            <button
              key={preset}
              type="button"
              onClick={() => {
                setCustomTopic(preset)
                if (onGenerateNew) onGenerateNew(preset)
              }}
              className="rounded-full border border-[#E2E6ED] bg-[#F8FAFC] px-3 py-1 text-[11px] font-medium text-[#475569] transition-all hover:border-[#3156A5] hover:bg-[#EEF3FC] hover:text-[#3156A5]"
            >
              {preset}
            </button>
          ))}
        </div>
      </div>

      {/* 2. Main Studio Canvas & Step Guide */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left / Full: Diagram Viewport */}
        <div
          className={`flex flex-col rounded-2xl border border-[#E2E6ED] bg-white shadow-xs overflow-hidden transition-all duration-300 ${
            isWideView ? 'lg:col-span-12' : 'lg:col-span-8'
          }`}
        >
          {/* Enhanced Control Toolbar */}
          <div className="flex flex-wrap items-center justify-between border-b border-[#E2E6ED] bg-[#F8FAFC] px-4 py-3 gap-3">
            {/* Play & Navigation Controls */}
            <div className="flex items-center gap-2">
              <Button
                variant="primary"
                size="sm"
                onClick={() => setIsPlaying(!isPlaying)}
                className="h-8 gap-1.5 px-3.5 text-xs shadow-xs"
              >
                {isPlaying ? <Pause size={14} /> : <Play size={14} />}
                <span>{isPlaying ? 'Pause' : 'Play Walkthrough'}</span>
              </Button>

              {/* Stepper with count */}
              <div className="flex items-center rounded-lg border border-[#E2E6ED] bg-white p-0.5">
                <button
                  type="button"
                  onClick={() => {
                    setIsPlaying(false)
                    setActiveStep((prev) => Math.max(prev - 1, 0))
                  }}
                  disabled={currentStep === 0}
                  className="h-7 w-7 flex items-center justify-center rounded text-[#64748B] hover:bg-[#F1F5F9] disabled:opacity-40"
                  title="Previous Step"
                >
                  <SkipBack size={13} />
                </button>

                <span className="px-3 font-mono text-xs font-bold text-[#172033]">
                  Step {currentStep + 1} of {nodes.length}
                </span>

                <button
                  type="button"
                  onClick={() => {
                    setIsPlaying(false)
                    setActiveStep((prev) => Math.min(prev + 1, nodes.length - 1))
                  }}
                  disabled={currentStep === nodes.length - 1}
                  className="h-7 w-7 flex items-center justify-center rounded text-[#64748B] hover:bg-[#F1F5F9] disabled:opacity-40"
                  title="Next Step"
                >
                  <SkipForward size={13} />
                </button>
              </div>

              <button
                type="button"
                onClick={() => {
                  setIsPlaying(false)
                  setActiveStep(0)
                }}
                className="h-8 w-8 flex items-center justify-center rounded-lg border border-[#E2E6ED] bg-white text-[#64748B] hover:bg-[#F1F5F9] transition-colors"
                title="Restart from Step 1"
              >
                <RotateCcw size={14} />
              </button>
            </div>

            {/* Viewport Zoom & Canvas Modes */}
            <div className="flex items-center gap-2">
              {/* Zoom Controls */}
              <div className="flex items-center rounded-lg border border-[#E2E6ED] bg-white p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setZoomScale((prev) => Math.max(0.65, +(prev - 0.15).toFixed(2)))}
                  className="h-7 w-7 flex items-center justify-center rounded text-[#64748B] hover:bg-[#F1F5F9]"
                  title="Zoom Out"
                >
                  <ZoomOut size={13} />
                </button>
                <button
                  type="button"
                  onClick={() => setZoomScale(1.0)}
                  className="px-2 font-mono text-[11px] font-bold text-[#172033] hover:text-[#3156A5]"
                  title="Reset Zoom to 100%"
                >
                  {Math.round(zoomScale * 100)}%
                </button>
                <button
                  type="button"
                  onClick={() => setZoomScale((prev) => Math.min(2.0, +(prev + 0.15).toFixed(2)))}
                  className="h-7 w-7 flex items-center justify-center rounded text-[#64748B] hover:bg-[#F1F5F9]"
                  title="Zoom In"
                >
                  <ZoomIn size={13} />
                </button>
              </div>

              {/* Orientation toggle */}
              <div className="flex items-center rounded-lg border border-[#E2E6ED] bg-white p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setOrientation('vertical')}
                  className={cn(
                    'rounded px-2.5 py-1 text-[11px] font-semibold transition-colors',
                    orientation === 'vertical' ? 'bg-[#EEF3FC] text-[#3156A5]' : 'text-[#64748B]'
                  )}
                >
                  Vertical ↓
                </button>
                <button
                  type="button"
                  onClick={() => setOrientation('horizontal')}
                  className={cn(
                    'rounded px-2.5 py-1 text-[11px] font-semibold transition-colors',
                    orientation === 'horizontal' ? 'bg-[#EEF3FC] text-[#3156A5]' : 'text-[#64748B]'
                  )}
                >
                  Horizontal →
                </button>
              </div>

              {/* Full Width / Split Toggle */}
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setIsWideView(!isWideView)}
                className="h-8 gap-1 px-2.5 text-xs text-[#475569] border border-[#E2E6ED] bg-white"
                title={isWideView ? 'Show Side Guide' : 'Expand Flowchart to Full Width'}
              >
                {isWideView ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
                <span>{isWideView ? 'Split View' : 'Full Canvas'}</span>
              </Button>

              <Button
                variant="ghost"
                size="sm"
                onClick={handleDownloadSVG}
                className="h-8 gap-1 px-2 text-xs text-[#64748B]"
                title="Download SVG image"
              >
                <Download size={13} />
                <span>SVG</span>
              </Button>

              <Button
                variant="ghost"
                size="sm"
                onClick={handleCopyMermaid}
                className="h-8 gap-1 px-2 text-xs text-[#64748B]"
                title="Copy Mermaid code"
              >
                {copiedMermaid ? <Check size={13} className="text-emerald-600" /> : <Copy size={13} />}
                <span>{copiedMermaid ? 'Copied' : 'Mermaid'}</span>
              </Button>
            </div>
          </div>

          {/* Active Step Indicator Pill */}
          {currentNode && (
            <div className="flex items-center justify-between border-b border-emerald-100 bg-emerald-50/80 px-5 py-2.5 text-xs">
              <div className="flex items-center gap-2.5">
                <span className="flex h-5 w-5 items-center justify-center rounded-full bg-emerald-600 font-mono text-[10px] font-bold text-white shadow-xs">
                  {currentStep + 1}
                </span>
                <span className="font-bold text-emerald-950 text-sm">
                  {currentNode.icon} {currentNode.label}
                </span>
              </div>
              <span className="text-[11px] font-semibold text-emerald-700">
                {isPlaying ? '⚡ Flowing to next stage...' : 'Paused • Click any node to inspect details'}
              </span>
            </div>
          )}

          {/* Large Diagram Canvas Viewport */}
          <div className="relative flex-1 overflow-auto bg-[#FAFCFF] p-8 min-h-[620px] lg:min-h-[720px] flex items-center justify-center">
            <div
              style={{
                transform: `scale(${zoomScale})`,
                transformOrigin: 'top center',
                transition: 'transform 0.2s ease-out',
              }}
            >
              <svg
                ref={svgRef}
                width={totalWidth}
                height={totalHeight}
                viewBox={`0 0 ${totalWidth} ${totalHeight}`}
                className="transition-all duration-300 drop-shadow-xs"
              >
                <defs>
                  <marker id="arrowhead-normal" markerWidth="12" markerHeight="12" refX="9" refY="5" orient="auto">
                    <polygon points="0 2, 10 5, 0 8" fill="#94A3B8" />
                  </marker>
                  <marker id="arrowhead-active" markerWidth="12" markerHeight="12" refX="9" refY="5" orient="auto">
                    <polygon points="0 2, 10 5, 0 8" fill="#10B981" />
                  </marker>
                  <marker id="arrowhead-passed" markerWidth="12" markerHeight="12" refX="9" refY="5" orient="auto">
                    <polygon points="0 2, 10 5, 0 8" fill="#3156A5" />
                  </marker>
                  <filter id="active-glow" x="-25%" y="-25%" width="150%" height="150%">
                    <feDropShadow dx="0" dy="0" stdDeviation="8" floodColor="#10B981" floodOpacity="0.5" />
                  </filter>
                </defs>

                {/* Connecting Lines */}
                {nodePositions.map((fromNode, i) => {
                  if (i >= nodePositions.length - 1) return null
                  const toNode = nodePositions[i + 1]
                  const isActiveEdge = currentStep === i
                  const isPassedEdge = currentStep > i

                  let pathD = ''
                  let labelX = 0
                  let labelY = 0

                  if (orientation === 'vertical') {
                    const x1 = fromNode.x + fromNode.width / 2
                    const y1 = fromNode.y + fromNode.height
                    const x2 = toNode.x + toNode.width / 2
                    const y2 = toNode.y
                    pathD = `M ${x1} ${y1} L ${x2} ${y2}`
                    labelX = x1 + 16
                    labelY = y1 + (y2 - y1) / 2
                  } else {
                    const x1 = fromNode.x + fromNode.width
                    const y1 = fromNode.y + fromNode.height / 2
                    const x2 = toNode.x
                    const y2 = toNode.y + toNode.height / 2
                    pathD = `M ${x1} ${y1} L ${x2} ${y2}`
                    labelX = x1 + (x2 - x1) / 2
                    labelY = y1 - 12
                  }

                  const edgeData = edges.find(
                    (e) => e.from_node === fromNode.id || e.from_node === String(fromNode.index + 1),
                  )
                  const edgeLabel = edgeData?.label || 'Next'

                  return (
                    <g key={`edge-${fromNode.id}-${toNode.id}`}>
                      {/* Track path */}
                      <path
                        d={pathD}
                        fill="none"
                        stroke={isPassedEdge ? '#93C5FD' : '#E2E6ED'}
                        strokeWidth={isActiveEdge ? '4' : '3'}
                      />

                      {/* Animated pulses */}
                      <path
                        d={pathD}
                        fill="none"
                        stroke={isActiveEdge ? '#10B981' : isPassedEdge ? '#3156A5' : '#CBD5E1'}
                        strokeWidth={isActiveEdge ? '4' : '3'}
                        className={isActiveEdge ? 'flow-active-edge' : 'flow-animated-edge'}
                        markerEnd={
                          isActiveEdge
                            ? 'url(#arrowhead-active)'
                            : isPassedEdge
                            ? 'url(#arrowhead-passed)'
                            : 'url(#arrowhead-normal)'
                        }
                      />

                      {edgeLabel && (
                        <text
                          x={labelX}
                          y={labelY}
                          fill={isActiveEdge ? '#047857' : '#64748B'}
                          fontSize="11"
                          fontFamily="ui-monospace, monospace"
                          fontWeight="700"
                          textAnchor="middle"
                        >
                          {edgeLabel}
                        </text>
                      )}
                    </g>
                  )
                })}

                {/* Big Node Cards */}
                {nodePositions.map((node) => {
                  const isActive = currentStep === node.index
                  const isPassed = currentStep > node.index
                  const styles = getNodeColor(node.node_type, isActive, isPassed)

                  return (
                    <g
                      key={node.id}
                      transform={`translate(${node.x}, ${node.y})`}
                      className="cursor-pointer transition-transform duration-200"
                      onClick={() => {
                        setActiveStep(node.index)
                        setSelectedNode(node)
                      }}
                      filter={isActive ? 'url(#active-glow)' : undefined}
                    >
                      {/* Card Body */}
                      <rect
                        x="0"
                        y="0"
                        width={node.width}
                        height={node.height}
                        rx="16"
                        ry="16"
                        className={cn(
                          'transition-all duration-200',
                          styles.bg,
                          styles.border,
                          selectedNode?.id === node.id && 'stroke-[#3156A5] stroke-[3.5]',
                        )}
                      />

                      {/* Step Number Circle */}
                      <g transform="translate(16, 16)">
                        <circle
                          cx="14"
                          cy="14"
                          r="14"
                          className={
                            isActive
                              ? 'fill-emerald-500'
                              : isPassed
                              ? 'fill-[#3156A5]'
                              : 'fill-[#CBD5E1]'
                          }
                        />
                        <text
                          x="14"
                          y="19"
                          textAnchor="middle"
                          fill="white"
                          fontSize="12"
                          fontFamily="ui-monospace, monospace"
                          fontWeight="bold"
                        >
                          {node.index + 1}
                        </text>
                      </g>

                      {/* Prominent Label */}
                      <text
                        x="54"
                        y="30"
                        fontSize="15"
                        fontWeight="700"
                        fill={isActive ? '#065F46' : '#172033'}
                      >
                        {node.icon || '📌'} {node.label.length > 36 ? `${node.label.slice(0, 34)}...` : node.label}
                      </text>

                      {/* Readable Descriptions */}
                      <text
                        x="16"
                        y="66"
                        fontSize="12"
                        fontWeight="500"
                        fill="#475569"
                        width={node.width - 32}
                      >
                        {node.description.length > 56
                          ? `${node.description.slice(0, 54)}...`
                          : node.description}
                      </text>
                      {node.description.length > 54 && (
                        <text
                          x="16"
                          y="86"
                          fontSize="11"
                          fill="#64748B"
                        >
                          {node.description.slice(54, 114)}
                          {node.description.length > 114 ? '...' : ''}
                        </text>
                      )}

                      {/* Stage Type Tag */}
                      <g transform={`translate(${node.width - 96}, ${node.height - 30})`}>
                        <rect
                          x="0"
                          y="0"
                          width="82"
                          height="20"
                          rx="6"
                          fill={
                            isActive
                              ? '#D1FAE5'
                              : node.node_type === 'decision'
                              ? '#FEF3C7'
                              : '#F1F5F9'
                          }
                        />
                        <text
                          x="41"
                          y="14"
                          textAnchor="middle"
                          fontSize="10"
                          fontWeight="700"
                          fill={
                            isActive
                              ? '#065F46'
                              : node.node_type === 'decision'
                              ? '#B45309'
                              : '#64748B'
                          }
                          fontFamily="ui-monospace, monospace"
                        >
                          {node.node_type.toUpperCase()}
                        </text>
                      </g>
                    </g>
                  )
                })}
              </svg>
            </div>
          </div>
        </div>

        {/* Right: Step Guide (collapsible when isWideView is active) */}
        {!isWideView && (
          <div className="lg:col-span-4 flex flex-col gap-4">
            <div className="rounded-2xl border border-[#E2E6ED] bg-white p-6 shadow-xs">
              <div className="flex items-center justify-between border-b border-[#E2E6ED] pb-3.5">
                <div className="flex items-center gap-2">
                  <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#EEF3FC] text-[#3156A5]">
                    <Layers size={16} />
                  </span>
                  <div>
                    <h4 className="text-sm font-bold text-[#172033]">Stage Deep-Dive</h4>
                    <p className="text-[11px] text-[#94A3B8]">
                      {selectedNode ? `Step ${selectedNode.id} of ${nodes.length}` : 'Select a node'}
                    </p>
                  </div>
                </div>

                {selectedNode && (
                  <span className="rounded-full bg-emerald-100 px-2.5 py-0.5 font-mono text-[10px] font-bold text-emerald-800">
                    {selectedNode.node_type.toUpperCase()}
                  </span>
                )}
              </div>

              {selectedNode ? (
                <div className="mt-4 space-y-4">
                  <div>
                    <h4 className="text-base font-bold text-[#172033] flex items-center gap-2">
                      <span className="text-xl">{selectedNode.icon}</span>
                      <span>{selectedNode.label}</span>
                    </h4>
                  </div>

                  <div>
                    <label className="text-[11px] font-bold text-[#64748B] uppercase tracking-wider">
                      What happens in this stage:
                    </label>
                    <p className="mt-1.5 rounded-xl border border-[#F1F5F9] bg-[#F8FAFC] p-3.5 text-xs leading-relaxed text-[#334155]">
                      {selectedNode.description}
                    </p>
                  </div>

                  {selectedNode.node_type === 'decision' && (
                    <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-3.5 text-xs text-amber-950">
                      <p className="font-bold text-amber-900">Decision Criteria:</p>
                      <p className="mt-1 leading-relaxed text-amber-800">
                        Evaluates statutory criteria to determine whether full formal reporting or conditional clearance applies.
                      </p>
                    </div>
                  )}

                  <div className="border-t border-[#F1F5F9] pt-3">
                    <Button
                      variant="primary"
                      className="w-full gap-2 text-xs h-10 shadow-xs"
                      onClick={() => {
                        if (onAskTutor) {
                          onAskTutor(
                            `Explain step "${selectedNode.label}" from the ${data.title} flowchart in detail with an intuitive analogy. What are the key inputs, methodologies, and potential roadblocks?`
                          )
                        }
                      }}
                    >
                      <Sparkles size={14} />
                      <span>Ask AI Tutor to Explain Simply →</span>
                    </Button>
                  </div>
                </div>
              ) : (
                <p className="mt-4 text-xs text-[#64748B]">Click any step in the flowchart to view its explanation.</p>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

function generateDefaultMermaid(nodes: FlowchartNode[], edges: FlowchartEdge[]): string {
  const lines = ['graph TD']
  nodes.forEach((n) => {
    const shape =
      n.node_type === 'decision'
        ? `{"${n.icon || '📌'} ${n.label}"}`
        : `["${n.icon || '📌'} ${n.label}"]`
    lines.push(`  ${n.id}${shape}`)
  })
  edges.forEach((e) => {
    const lbl = e.label ? `|${e.label}|` : ''
    lines.push(`  ${e.from_node} -->${lbl} ${e.to_node}`)
  })
  return lines.join('\n')
}
