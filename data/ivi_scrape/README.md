
## Описания и метаданные

Скрипт: `scripts/ivi_scrape/fetch_description_meta.py` (4 потока, докачка через `done()`).
Данные: `description/<movie|series>/<id>.md` (полное описание, synopsis, seasons_description), `meta/<movie|series>/<id>.md` (факты карточки), индекс `description/INDEX.csv` (kind,id,title,chars).
Источник: `videoinfo/v6` и `compilationinfo/v5` публичного API Иви, срез от 2026-12-05.

- Всего тайтлов в базе: 5000 (1916 movie, 3084 series).
- Получено: 5000 (описание + метаданные).
- Пустое описание: 0.
- Не найдено (missing): 0.
- Поле description хранится как отдал API, включая HTML-теги `<p>`. Ссылки на файлы трейлеров подписаны и со временем устаревают.

## Актёры и съёмочная группа

Скрипт `scripts/ivi_scrape/fetch_cast.py`, данные `data/ivi_scrape/cast/<movie|series>/<id>.md`, индекс `cast/INDEX.csv` (kind,id,title,people_count,actors_count).

- Эндпоинты: `video/persons/v5?id=` для фильмов, `compilation/persons/v5?id=` для сериалов. Ответ — список групп ролей с вложенными `persons`. Эндпоинт `persons/v5` параметр `id` игнорирует и отдаёт один и тот же общий список. Пагинация (`from`/`to`) на этих эндпоинтах ничего не меняет, один запрос возвращает полный список.
- Всего 5000 тайтлов: с составом 4974 (фильмы 1916, сериалы 3058), без состава 26 (все сериалы, в INDEX с `people_count=0`, файл не создан). У 94 тайтлов люди есть, но актёров нет (в основном мультфильмы и документальные).
- Порядок людей в таблицах — как отдаёт API. Дубляж («Актёр дубляжа») вынесен в «Прочее».

## Эпизоды сериалов

Скрипт `scripts/ivi_scrape/fetch_episodes.py`, папка `episodes/series/<id>.md`, индекс `episodes/INDEX.csv` (kind,id,title,count; count = число сохранённых серий).
Источники: `compilationinfo/v5` (seasons, seasons_content_total, seasons_description, total_contents) и `videofromcompilation/v7` (параметры `season=N`, `from`, `to`; `to` включительно, страницами по 100).
Охват: 3084 сериала из таблицы compilation; у 929 API вернул эпизоды, для остальных (нет сезонов, total_contents = 0) файл не создан. Сохранено 14 533 серии, около 9,3 тыс. из них с непустым описанием (у остальных поле description пусто на стороне Иви). Сериалов с более чем 300 сериями собрано полностью (макс. 820), `truncated: true` ни у одного нет. Объём около 11 МБ.
В файле: YAML (id, kind, title, source_url, seasons_count, total_contents, episodes_saved, fetched_at), на сезон раздел с описанием сезона, на серию номер, название, id эпизода на Иви, длительность в минутах и описание. `source_url` собран по шаблону `https://www.ivi.ru/watch/<id>`.

## Награды

Скрипт `scripts/ivi_scrape/fetch_awards.py`, папки `awards/movie/<id>.md`, `awards/series/<id>.md`, индекс `awards/INDEX.csv` (count = число номинаций и побед).
`awards/v5` отдаёт общий справочник из 25 премий (название, картинка, priority), одинаковый для любого id, поэтому он не привязан к тайтлу и не используется. Данные по тайтлу дал `video/awards/v5?id=ID`: премия, номинация, год, признак победы (`is_winner`), id персон на Иви (имён нет). Берутся только тайтлы с `has_awards = true` в карточке и непустым ответом.
Итог: 414 тайтлов (411 фильмов, 3 сериала), 2553 записи о наградах и номинациях, около 2 МБ.
