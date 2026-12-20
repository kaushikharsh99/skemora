import { useEffect, useRef } from 'react'

interface FieldHeroSceneProps {
  isDark: boolean
  imageSrc?: string | null
}

/**
 * Full-bleed horizon field behind the landing hero.
 * Uses a generated scene image when present, otherwise paints a quiet
 * layered mossy hillside + distant depth contours + seated researcher
 * at a softly lit CRT desk onto a crisp DPR-scaled canvas (zero text).
 */
export default function FieldHeroScene({ isDark, imageSrc }: FieldHeroSceneProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    if (imageSrc) return
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const draw = () => {
      const rect = canvas.getBoundingClientRect()
      const w = Math.max(320, Math.round(rect.width))
      const h = Math.max(320, Math.round(rect.height))
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      canvas.width = w * dpr
      canvas.height = h * dpr
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

      // Calm sky band (upper ~16%)
      ctx.fillStyle = isDark ? '#1a2216' : '#f2f0d4'
      ctx.fillRect(0, 0, w, h)

      const horizonY = h * 0.165

      // Vast sweeping meadow hillside (base fill using vertical tonal transition within one moss hue family)
      const hillGrad = ctx.createLinearGradient(0, horizonY - 6, 0, h)
      if (isDark) {
        hillGrad.addColorStop(0, '#3c521e')
        hillGrad.addColorStop(0.28, '#293a14')
        hillGrad.addColorStop(0.68, '#17230d')
        hillGrad.addColorStop(1, '#0b1207')
      } else {
        hillGrad.addColorStop(0, '#728939')
        hillGrad.addColorStop(0.18, '#536c25')
        hillGrad.addColorStop(0.5, '#334717')
        hillGrad.addColorStop(0.84, '#1b2b0e')
        hillGrad.addColorStop(1, '#101a08')
      }

      ctx.beginPath()
      ctx.moveTo(0, horizonY + 8)
      ctx.bezierCurveTo(w * 0.25, horizonY - 12, w * 0.72, horizonY - 4, w, horizonY + 10)
      ctx.lineTo(w, h)
      ctx.lineTo(0, h)
      ctx.closePath()
      ctx.fillStyle = hillGrad
      ctx.fill()

      // Soft sun-wash ridge bands giving monumental topographic depth
      for (let i = 0; i < 6; i++) {
        const y0 = horizonY + h * (0.04 + i * 0.13)
        ctx.beginPath()
        ctx.moveTo(0, y0)
        const amp = 10 + i * 5
        ctx.bezierCurveTo(w * 0.3, y0 - amp, w * 0.65, y0 + amp * 0.85, w, y0 - amp * 0.4)
        ctx.lineTo(w, h)
        ctx.lineTo(0, h)
        ctx.closePath()
        ctx.fillStyle = isDark
          ? `rgba(8, 13, 6, ${0.08 + i * 0.035})`
          : `rgba(14, 24, 7, ${0.045 + i * 0.025})`
        ctx.fill()
      }

      // Deterministic painterly grass strokes (no random flicker, subtle organic meadow depth)
      let seed = 1337
      const rand = () => {
        seed = (seed * 16807) % 2147483647
        return (seed - 1) / 2147483646
      }

      const strokeCount = Math.min(3400, Math.round((w * h) / 260))
      for (let i = 0; i < strokeCount; i++) {
        const rx = rand()
        const ry = Math.pow(rand(), 1.15)
        const x = rx * w
        const y = horizonY + 8 + ry * (h - horizonY - 8)
        const scale = 0.35 + ry * 1.45
        const len = (5 + rand() * 14) * scale
        const tilt = (rand() - 0.5) * 0.45

        const bright = rand() > 0.58
        if (bright) {
          ctx.strokeStyle = isDark
            ? `rgba(145, 168, 86, ${0.04 + (1 - ry) * 0.08})`
            : `rgba(176, 198, 96, ${0.05 + (1 - ry) * 0.14})`
        } else {
          ctx.strokeStyle = isDark
            ? `rgba(8, 12, 5, ${0.14 + ry * 0.2})`
            : `rgba(12, 22, 6, ${0.08 + ry * 0.22})`
        }
        ctx.lineWidth = 0.8 + scale * 0.65
        ctx.beginPath()
        ctx.moveTo(x, y)
        ctx.lineTo(x + tilt * len, y - len)
        ctx.stroke()
      }

      // Lone seated observer & softly glowing CRT terminal centered near the lower meadow
      const cx = w * 0.52
      const cy = Math.min(h * 0.72, h - 180)
      const figScale = Math.max(0.75, Math.min(1.08, w / 1280))

      ctx.save()
      ctx.translate(cx, cy)
      ctx.scale(figScale, figScale)

      // Subtle CRT light pool cast onto the grass directly around the desk
      const poolGrad = ctx.createRadialGradient(18, 42, 6, 12, 52, 130)
      poolGrad.addColorStop(0, isDark ? 'rgba(242, 237, 196, 0.24)' : 'rgba(246, 242, 205, 0.28)')
      poolGrad.addColorStop(0.55, isDark ? 'rgba(182, 198, 114, 0.08)' : 'rgba(186, 206, 110, 0.1)')
      poolGrad.addColorStop(1, 'rgba(0, 0, 0, 0)')
      ctx.fillStyle = poolGrad
      ctx.fillRect(-150, -70, 320, 220)

      // Desk shadow on grass
      ctx.fillStyle = 'rgba(5, 10, 3, 0.45)'
      ctx.beginPath()
      ctx.ellipse(-6, 78, 86, 10, 0, 0, Math.PI * 2)
      ctx.fill()

      // Wooden desk
      ctx.fillStyle = '#251d12'
      ctx.fillRect(-46, 18, 112, 7)
      ctx.fillRect(-40, 25, 6, 48)
      ctx.fillRect(54, 25, 6, 48)
      ctx.fillStyle = '#473924'
      ctx.fillRect(-46, 18, 112, 2)

      // Retro CRT monitor + soft glowing screen
      ctx.fillStyle = '#d8d3b3'
      ctx.beginPath()
      ctx.roundRect(10, -24, 44, 34, 4)
      ctx.fill()
      ctx.fillStyle = '#a8a283'
      ctx.fillRect(14, 10, 36, 8)
      ctx.fillStyle = '#f6f2cd'
      ctx.beginPath()
      ctx.roundRect(15, -19, 34, 24, 3)
      ctx.fill()
      // Tiny horizontal lines suggesting live layer telemetry on the CRT
      ctx.fillStyle = 'rgba(45, 74, 29, 0.35)'
      ctx.fillRect(20, -13, 18, 2)
      ctx.fillRect(20, -8, 24, 2)
      ctx.fillRect(20, -3, 14, 2)

      // Keyboard slab
      ctx.fillStyle = '#dad4b4'
      ctx.fillRect(12, 16, 30, 3)

      // Seated chair + figure silhouette (seen from behind)
      ctx.fillStyle = '#18140d'
      ctx.fillRect(-36, 36, 5, 38)
      ctx.fillRect(-10, 36, 5, 38)
      ctx.fillRect(-38, 32, 34, 5)
      // Trousers
      ctx.fillStyle = '#12150e'
      ctx.beginPath()
      ctx.roundRect(-34, 26, 28, 18, 4)
      ctx.fill()
      ctx.fillRect(-30, 42, 10, 28)
      ctx.fillRect(-16, 42, 10, 26)
      // Shirt lit softly on right shoulder by CRT glow
      ctx.fillStyle = '#cfd2ad'
      ctx.beginPath()
      ctx.roundRect(-36, -12, 36, 40, 8)
      ctx.fill()
      ctx.fillStyle = 'rgba(246, 242, 205, 0.65)'
      ctx.beginPath()
      ctx.roundRect(-14, -10, 14, 36, 6)
      ctx.fill()
      // Head
      ctx.fillStyle = '#1b1d14'
      ctx.beginPath()
      ctx.arc(-18, -24, 11, 0, Math.PI * 2)
      ctx.fill()

      ctx.restore()
    }

    draw()
    window.addEventListener('resize', draw)
    return () => window.removeEventListener('resize', draw)
  }, [isDark, imageSrc])

  if (imageSrc) {
    return (
      <div className="field-hero-media" aria-hidden="true">
        <img src={imageSrc} alt="" className="field-hero-img" />
        <div className="field-hero-vignette" />
      </div>
    )
  }

  return (
    <div className="field-hero-media" aria-hidden="true">
      <canvas ref={canvasRef} className="field-hero-canvas" />
      <div className="field-hero-vignette" />
    </div>
  )
}
