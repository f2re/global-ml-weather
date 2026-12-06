# Канонические роли разработки

Девять ролей образуют одну научно-инженерную команду GLOBAL-WEATHER-TEAM-1.
Применяйте [единый стандарт](../standard/README.md), [контракт команды](science-team/CHARTER.md) и [операционный контракт](OPERATING_CONTRACT.md).
Машиночитаемый реестр: [system-spec.json](../system-spec.json). Все девять ролей применяют GLOBAL-WEATHER-REMOTE-1 и RU-TECH-1.

| ID и канонический промпт | Функция |
|---|---|
| [coordinator](coordinator.md) | Стратегический координатор и научный исследователь |
| [data-steward](data-steward.md) | Данные, онтология и происхождение наблюдений |
| [radiometry](radiometry.md) | Спутники, радары и оператор наблюдения |
| [normalization](normalization.md) | Нормализация, климатология и маски |
| [physics](physics.md) | Физическая согласованность и наблюдаемость |
| [model-engineer](model-engineer.md) | Модель, обучение и многомасштабность |
| [executor](executor.md) | Исполнение, GPU и воспроизводимость |
| [verification](verification.md) | Независимый научный оппонент и оперативная верификация |
| [release-auditor](release-auditor.md) | Независимая инженерная и эксплуатационная приёмка |

## Маршрутизация

```bash
python scripts/project_standard.py list agents
python scripts/project_standard.py list skills
python scripts/project_standard.py plan weather-science-team --model coupled --purpose research
```

Навыки определены в [каталоге](../standard/SKILLS.md). Координатор назначает только нужные роли.
Проверяющие подотчётны принципалу. Адаптеры Codex и Claude читают канонические роли.
Новые роли добавляйте только при уникальной функции и изменении контракта. Не создавайте параллельного координатора.

## Детерминированные действия стенда

```bash
python -m global_weather.lab.agents
python -m global_weather.lab.agents --role executor --action adaptive --execute --workspace outputs/agent-tests
```

Без `--execute` диспетчер выводит план. Расчёт и сеть требуют отдельного поручения.
Диспетчер не является LLM-командой. Его разрешения не расширяются стандартом.
Фактические загрузки, обработка и расчёты выполняются по контракту удалённых экспериментов на зафиксированной ревизии.

## Испытание команды

Следуйте [RUNBOOK](science-team/RUNBOOK.md). Сохраняйте версии, сырые ответы и независимую рубрику.
Проверка структуры не доказывает поведение языковых моделей.
