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

## Предрегистрация научной приёмки coupled

Проверьте [паспорт слепого опыта](../experiments/coupled-blind-72h-20261207.json) из корня репозитория.

```bash
python scripts/project_standard.py plan weather-verification --model coupled --purpose research
python scripts/project_standard.py check-acceptance experiments/coupled-blind-72h-20261207.json
```

Код 2 означает, что паспорт содержит блокировки. JSON перечисляет их и фиксирует SHA256 паспорта.
Код 0 передаёт заполненный паспорт независимому проверяющему. Код 1 означает ошибку чтения или формата JSON.

Укажите в `splits` полуоткрытые интервалы фактической опоры данных в UTC.
Для `train` и `validation` учтите обучение, нормы, отбор станций и родительские веса.
В `previously_seen` включите просмотренные периоды, а в `guard` укажите исключённые интервалы.
Задайте `test_issue_periods` отдельно по трёхчасовой сетке UTC.
Входы от −12 ч и цели до +72 ч каждого выпуска должны входить в один интервал `test`.
Оставьте внутри его границ по 42 ч для исключения пересечений групп радиозондирования.

Зафиксируйте веса, источники, конфигурации, допуски и общую опору целей до просмотра оценок.
Свяжите паспорт с манифестом независимой опоры приземного давления в `surface_pressure_manifest_sha256`.
[Правило профильной выдачи](../docs/decisions/0039-coupled-pressure-issuance-support.md).
В протоколе оценивания задайте обязательные сроки, срезы, события, интервалы неопределённости и режимы отказа.
Укажите происхождение времени поступления данных. Для архивной задержки зафиксируйте правило в манифесте.
Хэш манифеста связывает паспорт с артефактом. Рецензент сверяет содержимое, SHA256 и происхождение файлов.
Владелец проекта подтверждает паспорт в `approval`. Разрешение на запуск оформляется после независимой проверки.
Научный допуск требует результатов опыта.

## Работа с агентами

В Codex или Claude Code откройте корень репозитория. Начните запрос с GLOBAL-WEATHER-STD-1.
Координатор выбирает навыки и роли из реестра. Число ролей не является показателем качества.
Нативные адаптеры ссылаются на канонические инструкции; они не являются новыми агентами.
При недоступности нативного делегирования применяйте ручной маршрут. Не заявляйте независимые вызовы без receipts.
Реальные LLM и доступы задаёт оператор. Не назначайте модель по имени персоны.

## Научные маршруты

[Модели](MODELS.md) описывают назначение и жизненный цикл. [SKILLS.md](SKILLS.md) даёт каталог навыков.
Для первого опыта используйте [научную программу](../agents/science-team/RESEARCH_PLAN.md).
