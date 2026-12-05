
## Описания и метаданные

Скрипт: `scripts/ivi_scrape/fetch_description_meta.py` (4 потока, докачка через `done()`).
Данные: `description/<movie|series>/<id>.md` (полное описание, synopsis, seasons_description), `meta/<movie|series>/<id>.md` (факты карточки), индекс `description/INDEX.csv` (kind,id,title,chars).
Источник: `videoinfo/v6` и `compilationinfo/v5` публичного API Иви, срез от 2026-12-05.

- Всего тайтлов в базе: 5000 (1916 movie, 3084 series).
- Получено: 5000 (описание + метаданные).
- Пустое описание: 0.
- Не найдено (missing): 0.
- Поле description хранится как отдал API, включая HTML-теги `<p>`. Ссылки на файлы трейлеров подписаны и со временем устаревают.
