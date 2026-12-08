-- SAMPLE DATA for a made-up factory ("Demo Metal Parts Sdn Bhd").
-- It is NOT real company data. It stands in for what a real company keeps in
-- its own systems, which public AI chatbots cannot see:
--   stock    -> WMS (Warehouse Management System): what is in the warehouse
--   orders   -> ERP (Enterprise Resource Planning): customer orders
--   machines -> MES (Manufacturing Execution System): the production floor
--
-- The factory_data tool loads this file into a temporary in-memory database
-- each time it runs, so the data is always fresh and can never be changed.
-- Due dates use date('now', ...) so "late" orders stay correct on any day
-- ('+8 hours' = Malaysia time, because servers usually run on UTC).

CREATE TABLE stock (
    sku           TEXT PRIMARY KEY,  -- product code
    name          TEXT,
    quantity      INTEGER,           -- how many are in the warehouse now
    reorder_level INTEGER,           -- buy more when quantity falls to this
    unit          TEXT,
    location      TEXT               -- shelf in the warehouse
);

INSERT INTO stock VALUES
    ('BOLT-M8',   'M8 hex bolt',             320,  500, 'pcs',    'A-03'),
    ('BOLT-M10',  'M10 hex bolt',           2400,  800, 'pcs',    'A-04'),
    ('NUT-M8',    'M8 nut',                 2600, 1000, 'pcs',    'A-05'),
    ('NUT-M10',   'M10 nut',                 450,  600, 'pcs',    'A-06'),
    ('WASH-M8',   'M8 washer',              5100, 1500, 'pcs',    'A-07'),
    ('BRKT-L50',  'L-bracket 50 mm',         180,  150, 'pcs',    'B-01'),
    ('BRKT-U75',  'U-bracket 75 mm',          40,  120, 'pcs',    'B-02'),
    ('HINGE-S',   'Steel hinge',             900,  300, 'pcs',    'B-05'),
    ('SHEET-2MM', 'Steel sheet 2 mm',         35,   60, 'sheets', 'C-01'),
    ('SHEET-3MM', 'Steel sheet 3 mm',         85,   40, 'sheets', 'C-02'),
    ('ROD-12',    'Steel rod 12 mm',         210,  100, 'rods',   'C-04'),
    ('PAINT-GRY', 'Grey powder coat',         18,   25, 'kg',     'D-01'),
    ('PAINT-BLK', 'Black powder coat',        60,   25, 'kg',     'D-02'),
    ('BOX-M',     'Carton box (medium)',     150,  400, 'pcs',    'E-01'),
    ('PALLET',    'Wooden pallet',            70,   30, 'pcs',    'E-03');

CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    customer TEXT,
    product  TEXT,
    quantity INTEGER,
    due_date TEXT,                   -- YYYY-MM-DD
    status   TEXT                    -- 'waiting for materials', 'in production', 'ready to ship', 'shipped'
);

INSERT INTO orders VALUES
    ('SO-1041', 'Alpha Motors',       'M8 hex bolt',      5000, date('now', '+8 hours', '-6 days'), 'shipped'),
    ('SO-1042', 'Alpha Motors',       'U-bracket 75 mm',   300, date('now', '+8 hours', '-2 days'), 'waiting for materials'),
    ('SO-1043', 'Borneo Furniture',   'Steel hinge',       400, date('now', '+8 hours', '+1 day'),  'ready to ship'),
    ('SO-1044', 'Kinta Electrical',   'L-bracket 50 mm',   250, date('now', '+8 hours', '+2 days'), 'in production'),
    ('SO-1045', 'Borneo Furniture',   'M10 hex bolt',     1200, date('now', '+8 hours', '+5 days'), 'in production'),
    ('SO-1046', 'Pearl Appliances',   'U-bracket 75 mm',   150, date('now', '+8 hours', '+7 days'), 'waiting for materials'),
    ('SO-1047', 'Kinta Electrical',   'M8 hex bolt',      2000, date('now', '+8 hours', '-1 day'),  'in production'),
    ('SO-1048', 'Straits Packaging',  'Steel rod 12 mm',   120, date('now', '+8 hours', '+12 days'), 'in production');

CREATE TABLE machines (
    machine_id             TEXT PRIMARY KEY,
    name                   TEXT,
    status                 TEXT,     -- 'running', 'stopped', 'maintenance'
    downtime_minutes_today INTEGER,
    last_issue             TEXT
);

INSERT INTO machines VALUES
    ('CNC-01',   'CNC milling machine 1', 'running',      15, 'Tool change took longer than planned'),
    ('CNC-02',   'CNC milling machine 2', 'stopped',      95, 'Spindle overheating, waiting for technician'),
    ('PRESS-01', 'Metal press 1',         'running',       0, 'None'),
    ('PRESS-02', 'Metal press 2',         'maintenance',  60, 'Scheduled hydraulic oil change'),
    ('PAINT-01', 'Powder coating line',   'running',      30, 'Low grey powder, slowed the line'),
    ('PACK-01',  'Packing station',       'running',      10, 'Ran short of medium carton boxes');
