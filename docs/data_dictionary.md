# Data Dictionary v1.2.0-pit-strict

**Дата обновления:** 2026-11-15  
**Ответственный:** Рома (Data Engineer)  
**Версия схемы:** v1.2.0-pit-strict

---

## Описание

Данный документ описывает схему данных для проекта обнаружения мошенничества. Все временные метки используются **исключительно как якоря для Point-in-Time (PIT) расчетов**, а не как признаки.

---

## Таблицы

### 1. accounts
Базовая информация об аккаунтах клиентов.

| Поле | Тип | Описание |
| :--- | :--- | :--- |
| `account_id` | `string` | Уникальный ID аккаунта (PK) |
| `created_at` | `datetime` | Дата и время создания аккаунта |
| `scheme_type` | `string` | Класс схемы поведения (целевая метка) |

**Классы `scheme_type`:**
- `normal` — честный клиент
- `serial_non_buyout` — серийные невыкупы
- `substitution` — подмена товара
- `empty_package` — пустая посылка
- `repeat_after_ban` — повторные аккаунты после бана
- `seller_boosting` — накрутка продавцов
- `honest_similar` — честные похожие клиенты (семья)

---

### 2. orders
Информация о заказах клиентов.

| Поле | Тип | Описание |
| :--- | :--- | :--- |
| `order_id` | `string` | Уникальный ID заказа (PK) |
| `account_id` | `string` | ID аккаунта (FK → accounts) |
| `created_at` | `datetime` | Дата и время создания заказа (**только якорь для PIT**) |
| `product_id` | `string` | ID товара (FK → products) |
| `variant_id` | `string` | ID варианта товара (FK → variants) |
| `pvz_id` | `string` | ID пункта выдачи (FK → pvz) |
| `seller_id` | `string` | ID продавца (FK → sellers) |
| `status` | `string` | Статус заказа: `bought`, `returned`, `cancelled` |

---

### 3. products
Справочник товаров.

| Поле | Тип | Описание |
| :--- | :--- | :--- |
| `product_id` | `string` | Уникальный ID товара (PK) |
| `category` | `string` | Категория товара |
| `is_rare` | `bool` | Флаг редкости товара |

---

### 4. variants
Варианты товаров (размер, цвет и т.д.).

| Поле | Тип | Описание |
| :--- | :--- | :--- |
| `variant_id` | `string` | Уникальный ID варианта (PK) |
| `product_id` | `string` | ID товара (FK → products) |
| `price` | `float` | Цена варианта |

---

### 5. bans
История блокировок аккаунтов.

| Поле | Тип | Описание |
| :--- | :--- | :--- |
| `ban_id` | `string` | Уникальный ID бана (PK) |
| `account_id` | `string` | ID аккаунта (FK → accounts) |
| `banned_at` | `datetime` | Дата и время блокировки |
| `reason` | `string` | Причина блокировки |
| `is_active` | `bool` | Активен ли бан в данный момент |

---

### 6. ip_events
События привязки IP-адресов к аккаунтам.

| Поле | Тип | Описание |
| :--- | :--- | :--- |
| `event_id` | `string` | Уникальный ID события (PK) |
| `account_id` | `string` | ID аккаунта (FK → accounts) |
| `ip` | `string` | IP-адрес |
| `event_time` | `datetime` | Время события |

---

### 7. device_events
События привязки устройств к аккаунтам.

| Поле | Тип | Описание |
| :--- | :--- | :--- |
| `event_id` | `string` | Уникальный ID события (PK) |
| `account_id` | `string` | ID аккаунта (FK → accounts) |
| `device_hash` | `string` | Хеш устройства |
| `event_time` | `datetime` | Время события |

---

### 8. pvz_cases
Кейсы по пунктам выдачи заказов (ПВЗ).

| Поле | Тип | Описание |
| :--- | :--- | :--- |
| `case_id` | `string` | Уникальный ID кейса (PK) |
| `order_id` | `string` | ID заказа (FK → orders) |
| `pvz_id` | `string` | ID пункта выдачи (FK → pvz) |
| `fault_side` | `string` | Виновная сторона: `client`, `pvz`, `seller` |
| `created_at` | `datetime` | Дата создания кейса |

**Важно:** Кейсы с `fault_side IN ('pvz', 'seller')` **НЕ снижают** `smoothed_buyout_share` клиента.

---

### 9. sellers
Справочник продавцов.

| Поле | Тип | Описание |
| :--- | :--- | :--- |
| `seller_id` | `string` | Уникальный ID продавца (PK) |
| `name` | `string` | Название продавца |

---

### 10. pvz
Справочник пунктов выдачи заказов.

| Поле | Тип | Описание |
| :--- | :--- | :--- |
| `pvz_id` | `string` | Уникальный ID ПВЗ (PK) |
| `name` | `string` | Название ПВЗ |

---

## Связи между таблицами
accounts (1) ←→ (N) orders
accounts (1) ←→ (N) bans
accounts (1) ←→ (N) ip_events
accounts (1) ←→ (N) device_events
orders (1) ←→ (N) pvz_cases
orders (N) → (1) products
orders (N) → (1) variants
orders (N) → (1) pvz
orders (N) → (1) sellers
products (1) ←→ (N) variants

---

## Важные правила

1. **Point-in-Time (PIT):** Все признаки рассчитываются строго до момента заказа (`event_time < order_created_at`)
2. **Leakage:** Запрещено использовать будущее (отзывы, рейтинги, регион доставки)
3. **ПВЗ/Продавец:** Возвраты по вине ПВЗ или продавца НЕ снижают `smoothed_buyout_share`
4. **Временные метки:** Используются только как якоря для PIT, не как признаки

---

## Версионирование

- **v1.2.0-pit-strict** (2026-11-15): Добавлена целевая метка `scheme_type` (multiclass)
- **v1.1.0** (2026-11-02): Добавлены таблицы `ip_events`, `device_events`
- **v1.0.0** (2026-10-15): Initial schema