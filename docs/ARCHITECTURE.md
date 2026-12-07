# Архитектура глобальной модели

`global-ml-weather` содержит несколько исследовательских моделей, но текущую архитектуру следует читать как две параллельные линии: Adaptive/Multimodal и Joint/Hydrostatic. Они используют общую инфраструктуру данных, сферической геометрии, нормировки, provenance, checkpoints, verification и выдачи, но имеют разные внутренние состояния и несовместимые веса.

Научно подтверждённых погодных весов для общего эксплуатационного прогноза в репозитории пока нет.

[Актуальный визуальный путеводитель](ARCHITECTURE_VISUAL_GUIDE.md).

## 1. Ветка Adaptive / Multimodal

`GlobalWeatherModel` остаётся исходным сравнительным графовым вариантом.

`AdaptiveWeatherModel` добавляет:

- обучаемое сжатие полной вертикали в `K=4/8/16/38` latent slots;
- стандартную конфигурацию `K=8`;
- `AdaptiveProcessor` с направленными сообщениями;
- многоуровневую down/up-иерархию сферического графа;
- state-conditioned смешивание горизонтального, вертикального и локального механизмов;
- причинный `analysis_state` и собственный background cycling;
- декодирование обратно в 37 изобарических уровней и поверхность.

`MultimodalWeatherModel` расширяет эту ветвь:

- `SparseObservationEncoder` для разреженных наблюдений;
- `SatelliteBank`;
- `ResUNet` + `MaskedConvGRU` для imager-последовательностей;
- microwave MLP + GRU для СВЧ-потоков;
- `SourceFusion` с cross-attention.

Спутниковые каналы имеют собственные нормы и маски. Перенос спутниковых признаков на сферическую сетку не объявляется консервативной перепроекцией физических полей.

Упрощённый тракт:

```text
causal observations / satellite sequences / static fields
  → modality-specific encoders
  → SourceFusion
  → physical vertical representation
  → attention compression to K=8
  → AdaptiveProcessor
  → attention expansion
  → 37 pressure levels + surface heads
```

`K` не является физическим уровнем давления.

## 2. Ветка Joint / Hydrostatic

Для реальных совместных GHCNh + IGRA опытов используется `JointObservationModel`, наследующий `HydrostaticFlowProfileModel`, который в свою очередь наследует `PressureProfileModel`.

Ключевое отличие от Adaptive: скрытое состояние Joint существует непосредственно на 37 физических уровнях:

```text
state: [Ncell, 37, hidden]
```

Обязательного промежуточного `K=8` в этой ветви нет.

Текущий Joint-контур намеренно не использует спутниковые параметры.

### PressureProfileModel

`PressureProfileModel` сохраняет давление наблюдений и размещает профильные измерения по ближайшим стандартным изобарическим уровням. Входы используют фактические время, координаты, давление, переменную и маску наличия.

### HydrostaticFlowProfileModel

Текущий физически ориентированный processor остаётся learned surrogate, а не finite-volume решателем primitive equations.

Горизонтальный обмен обусловлен:

- направлением ветра;
- градиентом геопотенциала вдоль ребра;
- ускорением Кориолиса;
- длиной и направлением ребра.

На Mesh-8 обмен выполняется по edge chunks, чтобы не материализовать весь тензор `3 932 160 × 37` рёбер одновременно.

Вертикальный обмен использует сухую потенциальную температуру. Положительный устойчивый скачок `θ` уменьшает latent mixing через интерфейс слоя.

Декодер:

- параметризует `T > 0`;
- параметризует `q > 0`;
- строит геопотенциал через `hydrostatic_projection`;
- не выдаёт learned omega в основном profile head.

Декодер задаёт разность геопотенциала между соседними изобарами в м²/с²
как `Rd × mean(Tv) × ln(p_lower/p_upper)`. Абсолютное положение столба
определяет взвешенная аппроксимация выходного геопотенциала. Для fixed DEM
высота поверхности не задаёт давление поверхности, поэтому проекция не
приравнивает геопотенциал DEM к геопотенциалу уровня 1000 гПа.

При выдаче `apply_forecast_physics` сравнивает геопотенциал изобар с
`g₀ × h_DEM` и диагностирует `omega` в Па/с на доступной опоре. Это
геометрическая оценка с приближением по высотному датуму. Точность
положения нижней границы зависит от ошибки прогнозного геопотенциала.
Маски обучающих целей остаются отдельными. Приземное давление из
станционной ветви относится к станциям и не заполняет глобальную сетку.
`integrate_hydrostatic_geopotential` требует явного давления поверхности
на той же сетке и используется отдельно от этого декодера.

[Гипсометрическое уравнение и виртуальная температура](https://www.ncl.ucar.edu/Document/Functions/Built-in/hydro.shtml).

### JointObservationModel

Surface-ветвь использует 12-часовую masked station history. `surface_encoder` и `GRUCell` вводят наземные наблюдения в профильное состояние с убывающим по log-pressure vertical weight.

Подготовленный static artifact добавляет:

- `terrain_elevation_m`;
- `terrain_land_fraction`;
- `terrain_slope`.

Surface head формирует station-native:

- `T`;
- `Td`;
- `u`, `v`;
- `Ps`;
- `MSLP`.

Hard-domain projection обеспечивает `T > 0`, `Td > 0`, `Td ≤ T`, `Ps > 0`, `MSLP > 0`.

## 3. Как связаны ветки

Исторические Adaptive/Multimodal и Joint/Hydrostatic checkpoints остаются самостоятельными и несовместимыми. Для нового эксперимента добавлен opt-in контур `coupled-multimodal-hydrostatic-v1`, который соединяет их функционально, но не смешивает старые веса автоматически.

```text
causal observations + satellites
  → MultimodalWeatherModel.analysis_state
  → [Ncell, K=8, H_analysis]
  → LatentToPressureBridge
  → [Ncell, 37, H_forecast]
  → HydrostaticFlowProfileModel / Joint surface head
  → autonomous forecast
```

В coupled-контуре Multimodal/Adaptive выполняет только анализ и ассимиляцию. Его собственный прогнозный decoder не используется. Joint/Hydrostatic выполняет прогнозную динамику, но его прежний ingest GHCNh/IGRA/станций не вызывается повторно. Это принципиально: одно наблюдение не должно дважды менять начальное состояние.

`LatentToPressureBridge` использует 37 запросов гидростатического фонового состояния и cross-attention к `K` латентным позициям анализа. Поправка ограничена gate-механизмом; свежий bridge инициализируется как no-op. Поэтому coupled checkpoint требует отдельного paired-обучения и не наследует skill старого R10 только от факта подключения модулей.

Общие элементы всех контуров:

- семейство сферических сеток и grid fingerprints;
- причинный отбор наблюдений;
- маски и provenance;
- атмосферные и source-specific нормы;
- подготовленный DEM и статические признаки;
- training/evaluation infrastructure;
- NPZ/GRIB2 issuance и telemetry.

### Нижняя граница профильной выдачи

Контур `coupled` допускает уровень при наличии независимой нижней оценки
приземного давления для этой ячейки и срока. Условие выдачи — `p ≤ pₛ,ниж`.
Без опоры ячейка сохраняет закрытую профильную маску. Станционный выход
сохраняет собственную опору. Наследуемый выпуск joint использует
геометрическую диагностическую маску. [Решение 0039](decisions/0039-coupled-pressure-issuance-support.md).

### Guarded online feedback

Для последующего самообучения используется существующая постоянная программа `CampaignStore` + `StepTrainer`. После поступления фактических целей система считает ошибку, формирует train-use только для неизменяемой роли `train`, смешивает свежие случаи с историческим replay и выполняет кандидатный optimizer step. Кандидат публикуется только если фиксированный validation/guard-набор улучшает primary metric и не нарушает guardrail-метрики. Отклонённый update не получает checkpoint generation и не создаёт `training_event`; следующая сессия восстанавливает последнюю авторитетную модель.

Быстрый loop обновляет bridge и прогнозную динамику/головы. Более редкий slow loop может размораживать Multimodal encoder/fusion после отдельной проверки. Текущий безопасный старт feedback соответствует квалифицированному Mesh-8 горизонту `+3 ч`; переход к `+72 ч` требует нового campaign contract и отдельной квалификации.

[Связанный анализ и online feedback](COUPLED_ONLINE_LEARNING.md) · [решение 0023](decisions/0023-coupled-assimilation-forecast-online-learning.md).

## 4. Сетка и физические признаки

Используется двойственная икосаэдрическая сетка, не H3 и не HEALPix.

Двенадцать ячеек имеют пять соседей, остальные обычно шесть. Иерархия содержит `10*4**level + 2` центров ячеек.

Для `mesh_level=8`:

- 655 362 центра ячеек;
- 1 310 720 сферических треугольников;
- 3 932 160 направленных рёбер;
- `sqrt(mean cell area) ≈ 27.898 км` как геометрический масштаб средней площади, а не доказанное метеорологическое разрешение.

HEALPix остаётся сравнительным направлением и не должен подписываться как текущая Mesh-8 геометрия.

## 5. Климатология и рельеф

NCEP1 1991–2020 существенно грубее Mesh-8. Контекст климатологии хранится на более грубой сетке и детерминированно отображается на Mesh-8. Это внешний условный признак, а не наблюдение и не способ повысить разрешение NCEP1.

Глобальный DEM подготавливается отдельно. На воде и в смешанных ячейках сохраняется независимая исходная орография, а не батиметрическая глубина.

## 6. Временная схема

Исходные атмосферные наблюдения используют 12-часовое окно. Будущие фактические наблюдения не подмешиваются в уже начатый выпуск.

Adaptive-контур имеет трёхчасовой шаг и архитектурный горизонт до 72 часов.

Для Mesh-8 Joint требуется различать:

- `joint-mesh8-qualification-r10`: ограниченная end-to-end квалификация `+3 ч`;
- `mesh8_research_training`: исследовательские конфигурации с rollout 3 ч, в том числе конфигурации до 4000 epochs;
- all-leads evaluation scripts: отдельный исследовательский путь, который не превращает frozen Mesh-8 checkpoint автоматически в квалифицированный 72-часовой operational inference.

Frozen Joint inference не имеет права превышать горизонт, записанный в checkpoint/config.

## 7. Postprocessing и новые physics helpers

Canonical issuance применяет `apply_forecast_physics` для профильных полей и формирует diagnostic omega и геометрическую below-ground mask.

Последние изменения добавили дополнительные механизмы:

- `apply_orographic_station_reduction`;
- `enforce_global_mass_and_tendency_bounds`;
- bias-aware masked loss helper;
- `integrate_hydrostatic_geopotential`;
- `ClimatologyAnomalyStepper`;
- `StationMicroclimateCorrector`.

Их статус различается. `scripts/evaluate_mesh8_all_leads.py` применяет эвристику стабилизации к выдаче на станциях и маркирует результаты как диагностику. Станционная выдача не подтверждает баланс массы атмосферы. `ClimatologyAnomalyStepper` и `StationMicroclimateCorrector` реализованы как классы, но не являются частью `JointObservationModel.forward()`. Terrain-anchored hydrostatic integration также не заменило canonical decoder path.

Документация должна различать «реализовано в репозитории» и «подключено к canonical train/inference graph».

## 8. Выходы и ограничения

На 37 изобарах выдаются `T`, `q`, `u`, `v`, геопотенциал и диагностический/маскированный `omega` согласно конкретному issuance path.

Joint surface outputs остаются station-native. Не следует автоматически называть их стандартными `2 m / 10 m` полями без соответствующего instrument-height контракта.

Регулярная GRIB-сетка является форматом выдачи и не определяет внутреннее разрешение модели.

Нормы GraphCast включены как реальные reference-файлы, но не покрывают все спутниковые каналы. Полный водно-энергетический бюджет, эксплуатационная калибровка всех приборов и подтверждённая многосезонная forecast skill остаются незакрытыми задачами.

[Обучение](TRAINING.md) · [Нормы](NORMALIZATION.md) · [Многомодальная ветвь](MULTIMODAL.md) · [Справочные данные](REFERENCE_DATA.md) · [План](ROADMAP.md) · [Mesh-8 R10](decisions/0018-mesh8-end-to-end-qualification.md)
