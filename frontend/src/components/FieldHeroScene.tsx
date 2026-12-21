interface FieldHeroSceneProps {
  isDark: boolean
  imageSrc: string
}

/**
 * Full-bleed horizon field behind the landing hero.
 */
export default function FieldHeroScene({ imageSrc }: FieldHeroSceneProps) {
  return (
    <div className="field-hero-media" aria-hidden="true">
      <img src={imageSrc} alt="" className="field-hero-img" />
      <div className="field-hero-vignette" />
    </div>
  )
}
