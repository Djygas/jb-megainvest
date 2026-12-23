# JB MegaInvest AI Pack 6.0.0

Опциональный компонент для JB MegaInvest v6.0 MEGA. Содержит переносимый Python 3.12
(Windows x64), CPU-сборку PyTorch 2.16.0, библиотеку `chronos-forecasting` 3.0.0
и вендоренный код финансовой foundation-модели Kronos (MIT). Веса моделей в архив
не входят и докачиваются в `%USERPROFILE%\.jb_megainvest\models`:

| Движок | Модель | Репозиторий Hugging Face | Лицензия | Вес |
|---|---|---|---|---:|
| `chronos3` | Chronos-3-mini (46M) | `amazon/chronos-3-mini` | Apache-2.0 | 93 МБ |
| `kronos` | Kronos-mini (4.1M) + Kronos-Tokenizer-2k | `NeoQuasar/Kronos-mini`, `NeoQuasar/Kronos-Tokenizer-2k` | MIT | 33 МБ |

Почему Kronos-mini, а не Kronos-small: на 2 vCPU Kronos-small (24.7M) показал ~90 с
на 14 дней × 3 сэмпла, тогда как Kronos-mini — ~12 с на 7 дней × 8 сэмплов и ~22 с
на 14 дней × 8 сэмплов. Kronos-mini используется только на горизонтах 7 и 14 дней.

## Протокол воркера

`runtime\python.exe worker.py` читает JSON из stdin, пишет финальный JSON в stdout,
а прогресс — в stderr строками `PROGRESS: ...`.

Действия: `ping`, `prepare` (скачать веса), `batch` (прогнозы для списка задач).

## Лицензии и благодарности

- Chronos-3 / chronos-forecasting — Apache License 2.0, © Amazon.com, Inc. or its affiliates.
- Kronos (код и веса) — MIT License, © Shiyu Chen et al. (NeoQuasar), https://github.com/shiyu-coder/Kronos
- PyTorch — BSD-3-Clause, © Meta Platforms, Inc. and affiliates.
- Transformers, Accelerate, Safetensors, Hugging Face Hub, Tokenizers, Datasets — Apache License 2.0, © Hugging Face.
- NumPy — BSD-3-Clause; pandas — BSD-3-Clause; PyArrow — Apache 2.0; Einops — MIT; Requests — Apache 2.0; tqdm — MPL-2.0 / MIT.
- Тексты лицензий Chronos-3 и Kronos находятся в карточках моделей и в `model/LICENSE`; при распространении сохраняйте уведомления об авторских правах.
