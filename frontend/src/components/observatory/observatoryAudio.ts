/**
 * Native Web Audio API subtle optical/mechanical tick synthesizer.
 * Strictly muted by default (enabled only after user clicks navbar speaker icon).
 * Zero external audio assets.
 */

export type OpticalTickKind = 'dial' | 'toggle' | 'step' | 'token'

class ObservatoryAudioEngine {
  private ctx: AudioContext | null = null
  private enabled = false
  private lastDialMs = 0

  setEnabled(next: boolean) {
    this.enabled = next
    if (!next && this.ctx && this.ctx.state === 'running') {
      void this.ctx.suspend().catch(() => {})
    }
  }

  private ensureCtx(): AudioContext | null {
    if (!this.enabled || typeof window === 'undefined') return null
    const AC = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
    if (!AC) return null
    if (!this.ctx) {
      this.ctx = new AC()
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => {})
    }
    return this.ctx
  }

  tick(kind: OpticalTickKind = 'toggle') {
    if (!this.enabled) return
    const nowMs = performance.now()
    if (kind === 'dial' && nowMs - this.lastDialMs < 48) return
    this.lastDialMs = nowMs

    const ctx = this.ensureCtx()
    if (!ctx) return

    const t = ctx.currentTime
    const osc = ctx.createOscillator()
    const gain = ctx.createGain()
    osc.connect(gain)
    gain.connect(ctx.destination)

    if (kind === 'dial') {
      osc.type = 'triangle'
      osc.frequency.setValueAtTime(620, t)
      osc.frequency.exponentialRampToValueAtTime(340, t + 0.024)
      gain.gain.setValueAtTime(0.022, t)
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.028)
      osc.start(t)
      osc.stop(t + 0.03)
    } else if (kind === 'token') {
      osc.type = 'sine'
      osc.frequency.setValueAtTime(520, t)
      osc.frequency.exponentialRampToValueAtTime(760, t + 0.045)
      gain.gain.setValueAtTime(0.03, t)
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.055)
      osc.start(t)
      osc.stop(t + 0.06)
    } else if (kind === 'step') {
      osc.type = 'sine'
      osc.frequency.setValueAtTime(280, t)
      osc.frequency.exponentialRampToValueAtTime(420, t + 0.055)
      gain.gain.setValueAtTime(0.028, t)
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.065)
      osc.start(t)
      osc.stop(t + 0.07)
    } else {
      osc.type = 'triangle'
      osc.frequency.setValueAtTime(780, t)
      osc.frequency.exponentialRampToValueAtTime(510, t + 0.032)
      gain.gain.setValueAtTime(0.025, t)
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.038)
      osc.start(t)
      osc.stop(t + 0.04)
    }
  }

  dispose() {
    if (this.ctx) {
      void this.ctx.close().catch(() => {})
      this.ctx = null
    }
  }
}

export const observatoryAudio = new ObservatoryAudioEngine()
