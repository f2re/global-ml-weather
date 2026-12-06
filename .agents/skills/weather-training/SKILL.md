---
name: weather-training
description: Обучение, конфигурации и guarded feedback.
---

# Обучение, конфигурации и guarded feedback

Идентификатор стандарта: GLOBAL-WEATHER-STD-1.
Владелец: `model-engineer`. Проверяющие: `executor`, `normalization`.
Применяйте GLOBAL-WEATHER-OPS-1, GLOBAL-WEATHER-TEAM-1 и корневой AGENTS.md.

## Когда применять

Новый эксперимент, обучение, продолжение или обновление весов.

## Входы и процедура

Прочитайте из корня репозитория:
- `agents/PIPELINE_CONTRACT.md`
- `agents/CONTINUOUS_TRAINING_CONTRACT.md`
- `docs/COUPLED_ONLINE_LEARNING.md`
- `standard/experiment-template.json`

Предрегистрируйте гипотезу, baseline, метрики, конфигурацию, ресурсы и стоп-условие.
Сохраните версии данных, норм, checkpoint и seed.
Применяйте решение 0005.
Для online update требуйте фактический target receipt и forecast-error receipt.
Не используйте validation/test/guard в optimizer.
Отклонённые обновления не публикуйте.

## Выход и приёмка

Верните task_id, версию входов, решение, доказательства, ограничения, артефакт и следующий проверяемый шаг.
Укажите pass/fail/unverified по критериям. При конфликте или отсутствии полномочий эскалируйте принципалу.

## Patterns

- Один владелец результата; проверка текущей версии.
- Раздельные факты, гипотезы, вычисления и неизвестность.

## Anti-patterns

Не запускать без поручения и бюджета.
Не подменять измерение климатологией.
Не менять критерии после теста.
