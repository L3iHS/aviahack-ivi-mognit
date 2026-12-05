import { useState } from 'react'
import { Backdrop, ReviewPanel, ReviewProvider } from './components/Review'
import { ConceptB } from './concepts/ConceptB'

export default function App() {
  const [showReview, setShowReview] = useState(false)

  return (
    <ReviewProvider>
    <div className="relative isolate flex min-h-dvh flex-col">
      <Backdrop />
      {showReview && <ReviewPanel />}
      <nav className="sticky top-0 z-50 flex h-20 items-center gap-3 border-b border-white/10 bg-bg/70 px-4 backdrop-blur-md sm:px-6" aria-label="Навигация">
        <span className="hidden font-display text-lg font-medium sm:block">Сеанс</span>
        <button
          type="button"
          onClick={() => setShowReview((v) => !v)}
          aria-expanded={showReview}
          className="ml-auto shrink-0 rounded-full border border-line px-4 py-2 text-sm font-medium hover:border-muted"
        >
          Ревью
        </button>
      </nav>
      <main className="flex flex-1 flex-col">
        <ConceptB />
      </main>
    </div>
    </ReviewProvider>
  )
}
