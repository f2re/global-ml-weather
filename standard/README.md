# GLOBAL-WEATHER-STD-1

Версия: 1.0.0. Стандарт научной разработки глобальной модели.
Это основной маршрут новых задач. Исторические решения и эксперименты сохраняются для воспроизводимости.

## Карта репозитория

| Объект | Единственный источник |
|---|---|
| Мандат и обязательные ограничения | [AGENTS.md](../AGENTS.md), [контракт команды](../agents/science-team/CHARTER.md) |
| Парадигма | [PARADIGM.md](PARADIGM.md) |
| Реестр моделей и навыков | [catalog.json](catalog.json) |
| Роли и испытания | [system-spec.json](../system-spec.json) |
| Канонические промпты | [agents/](../agents/README.md) |
| Канонические навыки | `.agents/skills/` |
| Адаптеры | `.codex/agents/`, `.claude/agents/`, `.claude/skills/` |
| Маршрутизация и проверка | [project_standard.py](../scripts/project_standard.py) |
| Поведенческие испытания | [RUNBOOK.md](../agents/science-team/RUNBOOK.md) |
| Эксперименты | [experiment-template.json](experiment-template.json) |
| Архив и очистка | [MIGRATION.md](MIGRATION.md) |

## Быстрый старт

Работайте из корня репозитория. Для проверки каталога требуется Python 3.10+ без PyTorch.
Команды не запускают LLM, обучение, загрузки или удалённые процессы.

```bash
python scripts/project_standard.py check
python scripts/project_standard.py list models
python scripts/project_standard.py list skills
python scripts/project_standard.py list agents
python scripts/project_standard.py describe model coupled
python scripts/project_standard.py plan weather-architecture --model coupled --purpose research
python scripts/project_standard.py plan weather-assimilation --model satellite-s3 --purpose smoke
python -m unittest discover -s tests -p test_project_standard.py -v
```

Новый реальный опыт начинается с разрешённого маршрута, предрегистрации и поручения принципала.
Режим reproduce требует явного выбора исторического контура. Он не возвращает его в основную ветвь исследований.
Оперативный запуск через стандарт пока заблокирован: отдельной научной приёмки нет.

## Работа с агентами

В Codex или Claude Code откройте корень репозитория. Начните запрос с GLOBAL-WEATHER-STD-1.
Координатор выбирает навыки и роли из реестра. Число ролей не является показателем качества.
Нативные адаптеры ссылаются на канонические инструкции; они не являются новыми агентами.
При недоступности нативного делегирования применяйте ручной маршрут. Не заявляйте независимые вызовы без receipts.
Реальные LLM и доступы задаёт оператор. Не назначайте модель по имени персоны.

## Научные маршруты

[Модели](MODELS.md) описывают назначение и жизненный цикл. [SKILLS.md](SKILLS.md) даёт каталог навыков.
Для первого опыта используйте [научную программу](../agents/science-team/RESEARCH_PLAN.md).
