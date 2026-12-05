import type { Metadata, Viewport } from 'next'
import { Onest, Unbounded } from 'next/font/google'
import './globals.css'

const onest = Onest({ subsets: ['latin', 'cyrillic'], variable: '--font-onest' })
const unbounded = Unbounded({ subsets: ['latin', 'cyrillic'], variable: '--font-unbounded', weight: ['600', '700'] })

export const metadata: Metadata = {
  title: 'Сеанс — прототип поиска кино по каталогу Иви',
  description: 'Три кликабельных варианта разделения нового поиска и ответа агенту в сервисе «Сеанс».',
}

export const viewport: Viewport = { themeColor: '#130e24' }

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="ru" className={`${onest.variable} ${unbounded.variable} bg-background`}>
      <body className="font-sans antialiased">{children}</body>
    </html>
  )
}
