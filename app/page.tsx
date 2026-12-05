import { Prototype } from '@/components/proto/prototype'
import { Comparison } from '@/components/proto/comparison'
import { Brand } from '@/components/seance/parts'

export default function Page() {
  return (
    <div className="mx-auto flex w-full max-w-[1500px] flex-col gap-6 px-4 py-6 sm:px-6">
      <header className="flex flex-col gap-2">
        <Brand />
        <h1 className="max-w-3xl text-balance text-3xl font-extrabold leading-tight sm:text-4xl">
          Новый поиск или ответ агенту: три способа разделить действия
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-muted-foreground text-pretty">
          Кликабельный прототип на демонстрационных данных. Выберите вариант и ширину, затем пройдите сценарии кнопками
          или руками: «не брат ты мне», «Брат», «Проверь в «Брате»», «Сдал последний экзамен, наконец добрался домой».
        </p>
      </header>
      <Prototype />
      <Comparison />
    </div>
  )
}
