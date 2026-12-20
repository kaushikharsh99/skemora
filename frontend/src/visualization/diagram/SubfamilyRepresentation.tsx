/**
 * Reusable Tier-2 Subfamily representation component.
 * Displays the shared subfamily computational pipeline, extracted architectural mechanisms,
 * tensor naming patterns, and alias compression without duplicating per-model logic.
 */
import React, { useMemo } from 'react'
import { extractSubfamilyCommonTraits } from '../../engine/domains/subfamilyMetadata'
import { FAMILY_PROFILES } from './FamilyRepresentation'
import type { DomainClassification } from '../../engine/domains/types'

export interface SubfamilyRepresentationProps {
  subfamilyId: string
  classification?: DomainClassification | null
  compact?: boolean
}

const OP_FILL: Record<string, string> = {
  io: '#f1f5f9',
  embed: '#ecfdf5',
  attention: '#e0e7ff',
  cross_attention: '#fce7f3',
  moe: '#fef3c7',
  mlp: '#f3e8ff',
  conv: '#ede9fe',
  ssm: '#cffafe',
  rnn: '#cffafe',
  graph_mp: '#d1fae5',
  spectral: '#e0e7ff',
  projector: '#fce7f3',
  sampler: '#fef3c7',
  renderer: '#ede9fe',
  pool: '#f1f5f9',
  head: '#f8fafc',
}

export const SubfamilyRepresentation: React.FC<SubfamilyRepresentationProps> = ({
  subfamilyId,
  classification,
  compact = false,
}) => {
  const traits = useMemo(
    () => extractSubfamilyCommonTraits(subfamilyId, classification),
    [subfamilyId, classification]
  )
  const profile = FAMILY_PROFILES[traits.domainFamily] ?? FAMILY_PROFILES.text
  const stages = traits.stageBadges.slice(0, 5)

  return (
    <section
      className="subfamily-rep-card"
      style={{
        background: 'var(--bg-surface)',
        border: '1px solid var(--border-subtle)',
        borderLeft: `3.5px solid ${profile.accent}`,
        borderRadius: 8,
        padding: compact ? '8px 10px' : '10px 12px',
        marginTop: 8,
      }}
      aria-label={`Subfamily: ${traits.title}`}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, marginBottom: 4 }}>
        <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--text-main)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
          Tier 2 · Subfamily Traits ({traits.priority})
        </span>
        <span style={{ fontSize: 10, fontFamily: 'ui-monospace, Menlo, monospace', color: 'var(--text-subtle)' }}>
          {traits.aliasCount} mapped aliases
        </span>
      </div>

      <div style={{ fontSize: 12.5, fontWeight: 700, color: 'var(--text-main)', marginBottom: 2 }}>
        {traits.title}
      </div>
      <div style={{ fontSize: 10.5, fontFamily: 'ui-monospace, Menlo, monospace', color: 'var(--text-muted)', marginBottom: 6 }}>
        {traits.subfamilyId}
      </div>

      {stages.length > 0 && (
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'stretch',
            gap: 5,
            padding: 6,
            background: 'var(--bg-app)',
            borderRadius: 6,
            border: '1px solid var(--border-subtle)',
            marginBottom: 6,
          }}
          role="list"
          aria-label="Subfamily shared stage pipeline"
        >
          {stages.map(st => {
            const fill = OP_FILL[st.opKind] ?? '#f8fafc'
            return (
              <div
                key={st.id}
                role="listitem"
                title={`${st.label} (${st.badge})`}
                style={{
                  flex: compact ? '1 1 82px' : '1 1 92px',
                  minWidth: 0,
                  padding: '4px 6px',
                  borderRadius: 5,
                  background: `light-dark(${fill}, #1a2842)`,
                  border: '1px solid var(--border-strong)',
                  textAlign: 'center',
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'center',
                  gap: 2,
                }}
              >
                <span style={{ fontSize: 10, fontWeight: 700, color: 'var(--text-main)', lineHeight: 1.2, overflowWrap: 'anywhere' }}>
                  {st.label}
                </span>
                <span style={{ fontSize: 8.5, fontWeight: 600, fontFamily: 'ui-monospace, Menlo, monospace', color: 'var(--text-muted)', lineHeight: 1.15, overflowWrap: 'anywhere' }}>
                  {st.badge}
                </span>
              </div>
            )
          })}
        </div>
      )}

      {!compact && (
        <div style={{ fontSize: 11, color: 'var(--text-muted)', lineHeight: 1.4 }}>
          <ul style={{ margin: '2px 0 0 16px', padding: 0 }}>
            {traits.sharedMechanisms.map(m => (
              <li key={m}>{m}</li>
            ))}
          </ul>
          {traits.tensorConventions.length > 0 && (
            <div style={{ marginTop: 4, fontSize: 10.5, color: 'var(--text-subtle)' }}>
              <strong>Tensor keys:</strong> <code>{traits.tensorConventions.join(', ')}</code>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
