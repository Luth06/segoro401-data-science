-- ============================================================================
-- Skema Database Aplikasi Kasir Pintar — Warung Kopi Segoro 401
-- Tim A26-CS253 (SBY ON TOP) | Kontrak Data DS -> FS
--
-- CATATAN ARSITEKTUR UNTUK TIM FS:
-- 1. Tabel `transactions` menampung data historis simulasi (1 baris = 1 item).
-- 2. Untuk checkout kasir multi-item di aplikasi produksi, FS dapat membuat
--    tabel header `orders` (order_id, datetime, total_amount, paid_amount,
--    change_amount, payment_method) berelasi 1-ke-banyak ke `transactions`
--    serta mencatat setiap mutasi stok di `stock_logs`.
-- ============================================================================

CREATE TABLE IF NOT EXISTS master_menu (
    menu_id             VARCHAR(16) PRIMARY KEY,
    menu_name           VARCHAR(100) NOT NULL,
    category            VARCHAR(50)  NOT NULL,
    unit                VARCHAR(20)  NOT NULL,
    unit_price          INTEGER      NOT NULL CHECK (unit_price > 0),
    avg_daily_qty       REAL         NOT NULL DEFAULT 0,
    train_avg_daily_qty REAL         NOT NULL DEFAULT 0,
    train_std_daily_qty REAL         NOT NULL DEFAULT 0,
    active_days         INTEGER      NOT NULL DEFAULT 0,
    total_qty           INTEGER      NOT NULL DEFAULT 0,
    safety_stock        INTEGER      NOT NULL CHECK (safety_stock >= 0),
    initial_stock       INTEGER      NOT NULL CHECK (initial_stock >= 0),
    current_stock       INTEGER      NOT NULL CHECK (current_stock >= 0),
    data_label          VARCHAR(20)  NOT NULL DEFAULT 'simulasi'
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id  INTEGER PRIMARY KEY,
    datetime        TEXT         NOT NULL,
    order_date      VARCHAR(10)  NOT NULL,
    menu_id         VARCHAR(16)  NOT NULL,
    menu_name       VARCHAR(100) NOT NULL,
    category        VARCHAR(50)  NOT NULL,
    unit            VARCHAR(20)  NOT NULL,
    quantity        INTEGER      NOT NULL CHECK (quantity > 0),
    unit_price      INTEGER      NOT NULL CHECK (unit_price > 0),
    total_price     INTEGER      NOT NULL CHECK (total_price = quantity * unit_price),
    payment_method  VARCHAR(30)  NOT NULL,
    data_label      VARCHAR(20)  NOT NULL DEFAULT 'simulasi',
    FOREIGN KEY (menu_id) REFERENCES master_menu(menu_id)
);

CREATE TABLE IF NOT EXISTS stock_logs (
    log_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    menu_id         VARCHAR(16)  NOT NULL,
    change_type     VARCHAR(20)  NOT NULL CHECK (change_type IN ('INITIAL', 'RESTOCK_IN', 'SALE_OUT', 'ADJUSTMENT')),
    qty_change      INTEGER      NOT NULL,
    stock_after     INTEGER      NOT NULL CHECK (stock_after >= 0),
    note            TEXT,
    created_at      TEXT         NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (menu_id) REFERENCES master_menu(menu_id)
);

CREATE INDEX IF NOT EXISTS idx_trx_order_date ON transactions(order_date);
CREATE INDEX IF NOT EXISTS idx_trx_menu_id    ON transactions(menu_id);
CREATE INDEX IF NOT EXISTS idx_trx_category   ON transactions(category);
CREATE INDEX IF NOT EXISTS idx_stock_menu_id  ON stock_logs(menu_id);