# Каталог моделей

Машиночитаемый источник: [catalog.json](catalog.json). Статус означает маршрут разработки, а не доказанную научную точность.
Опорный контур: joint-physical. Целевой кандидат: coupled. Оперативная модель не квалифицирована.

| ID | Жизненный цикл | Назначение | Реализация |
|---|---|---|---|
| `joint-physical` | reference | Текущий опорный наблюдательный прогноз: 37 уровней, совместные поверхностные и профильные цели; Mesh8 и 72-часовой rollout. Исторические отчёты не удостоверяют оперативный skill. | [JointObservationModel](../global_weather/joint_observation_model.py) |
| `coupled` | candidate | Целевая исследовательская композиция: причинный многомодальный анализ, latent bridge, гидростатическая динамика и guarded feedback. Нужны реальный bridge, три режима и независимая 72-часовая квалификация. | [CoupledAnalysisForecastModel](../global_weather/coupled.py) |
| `multimodal` | component | Многомодальный оператор анализа, спутниковые энкодеры и слияние источников. Самостоятельный decoder остаётся контрольным; не второй оперативный прогноз. | [MultimodalWeatherModel](../global_weather/multimodal/model.py) |
| `adaptive` | component | Направленный граф, адаптивные блоки и скрытая вертикаль. Базовый класс многомодального анализа и инженерный контроль. | [AdaptiveWeatherModel](../global_weather/adaptive.py) |
| `baseline` | control | Исходная сферическая модель и общие GraphOps, ForecastFrame. Сохраняется для тестов и сопоставления, не рекомендуется для нового реального обучения. | [GlobalWeatherModel](../global_weather/model.py) |
| `station-native` | historical | Исторический R3: станционный прогноз и общие наблюдательные операторы. Операторы используются новыми моделями; файл нельзя удалить. | [StationObservationModel](../global_weather/observation_model.py) |
| `profile-native` | historical | Ранние профильные опыты. Содержит ProfileDataset, конфигурацию и общие функции, необходимые последующим ветвям. | [ProfileObservationModel](../global_weather/profile_training.py) |
| `pressure-profile` | component | Общая 37-уровневая профильная динамика; R6–R8 не являются отдельными активными архитектурами. | [PressureProfileModel](../global_weather/profile_model_v2.py) |
| `seasonal-profile` | component | Профильная ветвь с сезонным климатическим контекстом, используемая как часть научной эволюции. | [SeasonalProfileModel](../global_weather/profile_seasonal_model.py) |
| `hydrostatic` | component | Гидростатическая проекция, направленная динамика, физические ограничения. Ядро Joint; наличие проекции не доказывает полные законы сохранения. | [HydrostaticFlowProfileModel](../global_weather/profile_hydrostatic_model.py) |
| `station-anomaly` | historical | Историческая станционная модель аномалий; сохраняется для сравнений и зависимости спутниковых прототипов. | [StationAnomalyModel](../global_weather/station_anomaly_model.py) |
| `unified` | historical | Отдельная историческая объединённая модель с выходом до 240 часов. Не является целевым 72-часовым контуром; воспроизведение по явному запросу. | [UnifiedObservationModel](../global_weather/unified_observation_model.py) |
| `satellite-s1` | synthetic-only | Радиометрический warmup. Генератор формирует synthetic/surrogate измерения; реальный приборный допуск не подтверждён. | [SatelliteRadiometricModel](../global_weather/satellite_radiometric_training.py) |
| `satellite-s2` | synthetic-only | Совместная clear-sky/AMV стадия использует synthetic/surrogate генератор S1. Только программное исследование спутниковой ветви. | [JointSatelliteStage2Model](../global_weather/satellite_joint_stage2_training.py) |
| `satellite-s3` | synthetic-only | All-sky/Arctic ice прототип: synthetic/surrogate генератор; календарь S3 пересекает validation. До реального допуска нужны калибровка, независимое разбиение и измеренные источники. | [JointSatelliteStage3Model](../global_weather/satellite_allsky_stage3_training.py) |

## Композиция

```text
наблюдения → multimodal (adaptive, baseline GraphOps)
           → coupled / LatentToPressureBridge
           → joint-physical / hydrostatic / pressure-profile
           → прогноз +3…+72 ч → независимая верификация
```

Это целевая исследовательская композиция. Не утверждайте готовность трёх режимов или всех продуктов.
Отдельно сохраняйте опорную модель joint-physical, чтобы сравнение не зависело от нового bridge.
Старые классы входят в граф зависимостей. Удаление класса без миграции зависимостей недопустимо.

## Блокеры

- S1–S3 содержат synthetic/surrogate генераторы. Не квалифицируйте их как обучение на реальных радиансах.
- Календарь S3 пересекает заявленный validation. Проверьте фактический train и независимые периоды перед реальным опытом.
- Не подтверждены актуальные веса, ресурсный бюджет и численные пороги оперативной пригодности.
- Для coupled требуется отдельное paired-обучение и независимый эксперимент по 72-часовой траектории.

```bash
python scripts/project_standard.py list models
python scripts/project_standard.py describe model joint-physical
python scripts/project_standard.py plan weather-architecture --model coupled --purpose research
```
