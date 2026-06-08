-- Canonical ID Mapping Table
-- Stores the authoritative record_id → canonical_id mapping
-- produced by the Splink deduplication pipeline.

CREATE TABLE IF NOT EXISTS customer_canonical_ids (
    record_id        VARCHAR(20)  NOT NULL,
    canonical_id     VARCHAR(20)  NOT NULL,
    match_confidence DECIMAL(5,4),
    is_canonical     BOOLEAN      GENERATED ALWAYS AS (record_id = canonical_id) STORED,
    created_at       TIMESTAMP    DEFAULT NOW(),
    updated_at       TIMESTAMP    DEFAULT NOW(),
    CONSTRAINT pk_canonical PRIMARY KEY (record_id)
);

CREATE INDEX idx_canonical_id ON customer_canonical_ids (canonical_id);
CREATE INDEX idx_is_canonical  ON customer_canonical_ids (is_canonical);

-- View: unique canonical customers (one row per entity)
CREATE OR REPLACE VIEW canonical_customers AS
SELECT
    c.canonical_id,
    cu.first_name,
    cu.last_name,
    cu.email,
    cu.phone,
    cu.zip,
    COUNT(*) OVER (PARTITION BY c.canonical_id) AS duplicate_count
FROM customer_canonical_ids c
JOIN customers cu ON cu.record_id = c.canonical_id
WHERE c.is_canonical = TRUE;

-- Query: find all duplicate variants of a canonical customer
SELECT
    cid.record_id,
    cid.canonical_id,
    cid.match_confidence,
    cid.is_canonical,
    c.first_name,
    c.last_name,
    c.email,
    c.phone
FROM customer_canonical_ids cid
JOIN customers c ON c.record_id = cid.record_id
WHERE cid.canonical_id = 'REC00001234'
ORDER BY cid.is_canonical DESC, cid.match_confidence DESC;
