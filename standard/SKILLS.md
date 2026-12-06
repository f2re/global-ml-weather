# Каталог навыков и моделей LLM

Канонический навык хранится в `.agents/skills/`. Claude Code использует короткий адаптер.
Роли описаны в [реестре](../agents/README.md) и [system-spec.json](../system-spec.json).
Платформенный адаптер не добавляет новую роль или право. Реестр навыков: [catalog.json](catalog.json).

| Навык | Назначение | Владелец | Контроль |
|---|---|---|---|
| [weather-science-team](../.agents/skills/weather-science-team/SKILL.md) | Оркестрация, научная стратегия и аккордное исследование | `coordinator` | `verification`, `release-auditor` |
| [weather-observations](../.agents/skills/weather-observations/SKILL.md) | Каталог, QC и причинность наблюдений | `data-steward` | `radiometry`, `normalization` |
| [weather-assimilation](../.agents/skills/weather-assimilation/SKILL.md) | Радиометрия, МРЛ и адаптивная ассимиляция | `radiometry` | `physics`, `data-steward` |
| [weather-normalization](../.agents/skills/weather-normalization/SKILL.md) | Нормы, климатология и независимые разбиения | `normalization` | `data-steward`, `verification` |
| [weather-architecture](../.agents/skills/weather-architecture/SKILL.md) | Физика, графы, архитектура и жизненный цикл модели | `model-engineer` | `physics`, `verification` |
| [weather-training](../.agents/skills/weather-training/SKILL.md) | Обучение, конфигурации и guarded feedback | `model-engineer` | `executor`, `normalization` |
| [weather-verification](../.agents/skills/weather-verification/SKILL.md) | Независимая научная критика и skill | `verification` | `physics`, `normalization` |
| [weather-operations](../.agents/skills/weather-operations/SKILL.md) | Ресурсы, удалённые расчёты и трёхчасовой цикл | `executor` | `model-engineer`, `release-auditor` |
| [weather-products](../.agents/skills/weather-products/SKILL.md) | Прогностические продукты и опасные явления | `verification` | `physics`, `model-engineer` |
| [weather-release](../.agents/skills/weather-release/SKILL.md) | Приёмка, публикация и воспроизводимость | `release-auditor` | `verification`, `executor` |

## Политика выбора языковой модели

Конкретные поставщики и модели не закреплены: фактическая среда не подтверждена.
Для сложной научной задачи используйте доступную модель рассуждения. Для локальной реализации выбирайте модель с разрешёнными инструментами работы с кодом.
Для независимой приёмки нужен отдельный контекст. Другая модель допустима только по поручению оператора.
Записывайте идентификаторы модели, сессии, версию промпта, доступные инструменты, бюджет и фактические события делегирования.
Не считайте модели независимыми только из-за разных имён ролей.
Сравнивайте команду с сильным одиночным промптом на одинаковых условиях. Программа E01–E14 сохраняется.

```bash
python scripts/project_standard.py list agents
python scripts/project_standard.py list skills
python scripts/project_standard.py describe skill weather-assimilation
```
