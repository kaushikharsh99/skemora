import SkemoraObservatory from './observatory/SkemoraObservatory'

interface HomePageProps {
  onSelect: (id: string, opts?: { view?: '2d' | '3d'; preset?: 1 | 2 | 3; compare?: string }) => void
  onOpenGallery: () => void
  onOpenTheme: () => void
  cleanModelId: (raw: string) => string | null
  isFullHfUrl: (raw: string) => boolean
}

export default function HomePage(props: HomePageProps) {
  return <SkemoraObservatory {...props} />
}
