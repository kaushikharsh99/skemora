import { useEffect, useRef, useState } from 'react'
import type { ArchSpec } from '../../engine/spec'
import { CheckIcon, CloseIcon, ExternalLinkIcon } from '../../shared/ui/Icons'

export type CustomRequestScope =
  | 'New Subfamily Support'
  | 'Model Config / Pipeline Adapter'
  | 'Custom 3D Model'
  | 'Custom Watch Live Explanation'
  | 'Custom 2D Diagram'
  | 'Fix Formula / Accuracy'
  | 'Incorrect 2D Diagram'
  | 'Incorrect 3D View'
  | 'Incorrect Watch Live Explanation'
  | 'Wrong Parameter / Shape'
  | 'Config / Tokenizer Bug'

export interface CustomModelRequestModalProps {
  open: boolean
  onClose: () => void
  modelId: string
  spec: ArchSpec | null
  mode?: 'request' | 'report' | 'subfamily'
  initialScope?: CustomRequestScope
  errorMessage?: string
}

const SUBFAMILY_SCOPES: CustomRequestScope[] = [
  'New Subfamily Support',
  'Model Config / Pipeline Adapter',
  'Custom 3D Model',
  'Custom Watch Live Explanation',
]

const REQUEST_SCOPES: CustomRequestScope[] = [
  'Custom 3D Model',
  'Custom Watch Live Explanation',
  'Custom 2D Diagram',
  'Fix Formula / Accuracy',
]

const REPORT_SCOPES: CustomRequestScope[] = [
  'Incorrect 2D Diagram',
  'Incorrect 3D View',
  'Incorrect Watch Live Explanation',
  'Wrong Parameter / Shape',
  'Config / Tokenizer Bug',
]

export default function CustomModelRequestModal({
  open,
  onClose,
  modelId,
  spec,
  mode = 'request',
  initialScope,
  errorMessage,
}: CustomModelRequestModalProps) {
  const isReport = mode === 'report'
  const isSubfamily = mode === 'subfamily'
  const scopesList = isReport ? REPORT_SCOPES : isSubfamily ? SUBFAMILY_SCOPES : REQUEST_SCOPES
  const resolvedInitial: CustomRequestScope =
    initialScope ??
    (isReport
      ? 'Incorrect Watch Live Explanation'
      : isSubfamily
        ? 'New Subfamily Support'
        : 'Custom Watch Live Explanation')

  const [selectedScopes, setSelectedScopes] = useState<Set<CustomRequestScope>>(
    () =>
      new Set(
        isReport
          ? [resolvedInitial]
          : isSubfamily
            ? [resolvedInitial, 'Model Config / Pipeline Adapter']
            : [resolvedInitial, 'Custom 3D Model']
      )
  )
  const [notes, setNotes] = useState('')
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    if (!open) return
    setSelectedScopes(
      new Set(
        isReport
          ? [resolvedInitial]
          : isSubfamily
            ? [resolvedInitial, 'Model Config / Pipeline Adapter']
            : [resolvedInitial, 'Custom 3D Model']
      )
    )
    setNotes('')
    setCopied(false)
  }, [open, resolvedInitial, isReport, isSubfamily, modelId])

  const modalRef = useRef<HTMLDivElement>(null)
  const prevFocusRef = useRef<HTMLElement | null>(null)
  const copyTimerRef = useRef<number | null>(null)

  useEffect(() => {
    return () => {
      if (copyTimerRef.current != null) window.clearTimeout(copyTimerRef.current)
    }
  }, [])

  useEffect(() => {
    if (!open) return
    prevFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null
    const focusables = () =>
      Array.from(
        modalRef.current?.querySelectorAll<HTMLElement>('button, a[href], textarea, input, select, [tabindex]:not([tabindex="-1"])') ?? []
      ).filter(el => !el.hasAttribute('disabled'))
    focusables()[0]?.focus()
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        onClose()
      } else if (e.key === 'Tab') {
        const list = focusables()
        if (list.length === 0) return
        const first = list[0]
        const last = list[list.length - 1]
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault()
          last.focus()
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault()
          first.focus()
        }
      }
    }
    window.addEventListener('keydown', onKey, true)
    return () => {
      window.removeEventListener('keydown', onKey, true)
      prevFocusRef.current?.focus()
    }
  }, [open, onClose])

  if (!open) return null

  const subfamily = spec?.domainClassification?.subfamilyId || spec?.subfamilyGraph?.subfamilyId || spec?.modality || 'custom'
  const domainLabel = spec?.domainClassification?.domainLabel || spec?.subfamilyGraph?.domainLabel || 'Model Architecture'
  const archName = spec?.architecture || spec?.structural?.pipelineClass || spec?.model_type || 'Unknown'
  const scopeList = selectedScopes.size > 0 ? Array.from(selectedScopes) : [resolvedInitial]

  const unavailableReason = errorMessage?.trim() || 'Architecture Unavailable — configuration could not be parsed.'

  const issueTitle = isReport
    ? `[Bug / Correction]: ${modelId} (${archName})`
    : isSubfamily
      ? `[Request for a Subfamily]: ${modelId}`
      : `[Custom Model Request]: ${modelId} (${subfamily})`
  const issueBody = isReport
    ? [
        '## Model Error Report & Requested Correction',
        `- **Model ID:** \`${modelId}\``,
        `- **Modality / Architecture:** \`${spec?.modality ?? 'unknown'}\` / \`${archName}\``,
        `- **Domain / Subfamily:** \`${domainLabel}\` / \`${subfamily}\``,
        `- **Affected Areas:** ${scopeList.map(s => `\`${s}\``).join(', ')}`,
        '',
        '## What Looks Incorrect & Suggested Correction',
        notes.trim() || '_Reported an inaccuracy or improvement for the visualization, specs, or live explanation._',
      ].join('\n')
    : isSubfamily
      ? [
          '## Model Repository',
          `- **Model ID:** \`${modelId}\``,
          `- **Status / Error:** ${unavailableReason}`,
          '',
          '## Requested Subfamily / Architecture',
          `- **Requested Scope:** ${scopeList.map(s => `\`${s}\``).join(', ')}`,
          '',
          '## Additional Context',
          notes.trim() || '_Requested support for a missing model architecture or subfamily._',
        ].join('\n')
      : [
          '## Custom Model / Explanation Request',
          `- **Model ID:** \`${modelId}\``,
          `- **Detected Domain / Subfamily:** \`${domainLabel}\` / \`${subfamily}\``,
          `- **Architecture / Pipeline:** \`${archName}\``,
          `- **Current Mode:** ${spec?.modality === 'structural' ? 'Structural SafeTensors Auto-Discovery' : 'Composable Subfamily Auto-Discovery'}`,
          `- **Requested Upgrades:** ${scopeList.map(s => `\`${s}\``).join(', ')}`,
          '',
          '## Notes / Specific Details',
          notes.trim() || '_Requested custom hand-tuned 2D/3D architecture diagram and Watch Live Explanation._',
        ].join('\n')

  const templateQuery = isSubfamily ? 'template=request_subfamily.md&' : ''
  const githubIssueUrl =
    `https://github.com/kaushikharsh99/skemora/issues/new` +
    `?${templateQuery}labels=${encodeURIComponent(isReport ? 'bug,model-accuracy' : 'model-support,enhancement')}` +
    `&title=${encodeURIComponent(issueTitle)}` +
    `&body=${encodeURIComponent(issueBody)}`

  const toggleScope = (scope: CustomRequestScope) => {
    setSelectedScopes(prev => {
      const next = new Set(prev)
      if (next.has(scope)) {
        if (next.size > 1) next.delete(scope)
      } else {
        next.add(scope)
      }
      return next
    })
  }

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(`${issueTitle}\n\n${issueBody}`)
      setCopied(true)
      if (copyTimerRef.current != null) window.clearTimeout(copyTimerRef.current)
      copyTimerRef.current = window.setTimeout(() => {
        setCopied(false)
        copyTimerRef.current = null
      }, 2200)
    } catch {
      // Clipboard fallback ignored if blocked in non-HTTPS test context
    }
  }

  return (
    <div
      className="custom-request-backdrop"
      role="presentation"
      onClick={e => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div
        ref={modalRef}
        className="custom-request-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="custom-request-title"
      >
        <div className="custom-request-header">
          <div>
            <h3 id="custom-request-title">
              {isReport
                ? 'Report Error or Incorrectness'
                : isSubfamily
                  ? 'Request for a Subfamily'
                  : 'Request Custom Model & Live Explanation'}
            </h3>
            <p className="custom-request-subtitle">
              {isReport
                ? 'Report an incorrect parameter, tensor shape, 2D/3D diagram connection, or live explanation step, or suggest a correction.'
                : isSubfamily
                  ? 'Request architecture or subfamily support for a repository that could not be parsed automatically.'
                  : 'Submit feedback for model metadata and SafeTensors.'}
            </p>
          </div>
          <button
            type="button"
            className="custom-request-close"
            onClick={onClose}
            aria-label="Close request window"
          >
            <CloseIcon size={14} />
          </button>
        </div>

        <div className="custom-request-body">
          <div className="custom-request-notice-box">
            <strong>
              {isReport
                ? 'Report an error or request a correction:'
                : isSubfamily
                  ? 'Why this architecture is currently unavailable:'
                  : 'Model feedback:'}
            </strong>
            <p>
              {isReport
                ? <>Spotted an issue in <code>{archName}</code> (<code>{subfamily}</code>)? Describe any discrepancy in tensor shapes, layer parameters, 2D/3D topology, or Watch Live Explanation steps so maintainers can correct it.</>
                : isSubfamily
                  ? `${unavailableReason} Submitting this opens the GitHub "Request for a Subfamily" template with the repository ID and diagnostic details pre-filled.`
                  : <>Submit requested improvements for <code>{subfamily}</code>.</>}
            </p>
          </div>

          <div className="custom-request-meta-grid">
            <div>
              <span className="meta-k">Model</span>
              <code className="meta-v">{modelId}</code>
            </div>
            <div>
              <span className="meta-k">
                {isReport ? 'Architecture / Modality' : isSubfamily ? 'GitHub Template' : 'Detected Subfamily'}
              </span>
              <code className="meta-v">
                {isReport
                  ? `${archName} (${spec?.modality ?? 'custom'})`
                  : isSubfamily
                    ? 'Request for a Subfamily'
                    : subfamily}
              </code>
            </div>
          </div>

          <div className="custom-request-field">
            <span className="field-label">{isReport ? 'Where did you notice the issue?' : 'What are you requesting?'}</span>
            <div className="custom-request-scopes">
              {scopesList.map(scope => {
                const active = selectedScopes.has(scope)
                return (
                  <button
                    key={scope}
                    type="button"
                    aria-pressed={active}
                    className={`scope-chip ${active ? 'is-active' : ''}`}
                    onClick={() => toggleScope(scope)}
                  >
                    {scope}
                  </button>
                )
              })}
            </div>
          </div>

          <label className="custom-request-field">
            <span className="field-label">
              {isReport
                ? 'Describe the error or incorrectness (expected vs shown)'
                : 'Instructions / what looks wrong or needs customization (optional)'}
            </span>
            <textarea
              rows={3}
              value={notes}
              onChange={e => setNotes(e.target.value)}
              placeholder={
                isReport
                  ? 'e.g., Layer norm type is shown as LayerNorm instead of RMSNorm, or Step 4 tensor shape shows [B, 1024] instead of [B, 3072]...'
                  : 'e.g., Missing custom audio cross-attention bridge, layer count should be 32, or request dedicated 3D step narration for this model...'
              }
            />
          </label>
        </div>

        <div className="custom-request-footer">
          <button type="button" className="toolbar-btn" onClick={handleCopy}>
            {copied ? <CheckIcon size={13} /> : null}
            <span>{copied ? 'Copied Details' : isReport ? 'Copy Error Report' : 'Copy Request Text'}</span>
          </button>
          <a
            href={githubIssueUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="btn-submit-request"
          >
            <span>{isReport ? 'Report Issue on GitHub' : 'Submit Request on GitHub'}</span>
            <ExternalLinkIcon size={12} />
          </a>
        </div>
      </div>
    </div>
  )
}
