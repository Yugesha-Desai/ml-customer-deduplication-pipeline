-- Deduplication Lookup & Reconciliation Queries

-- 1. Dedup coverage summary
SELECT
    COUNT(*)                                        AS total_records,
    COUNT(DISTINCT canonical_id)                    AS unique_entities,
    COUNT(*) - COUNT(DISTINCT canonical_id)         AS duplicate_records,
    ROUND(
        100.0 * (COUNT(*) - COUNT(DISTINCT canonical_id)) / COUNT(*), 2
    )                                               AS duplicate_rate_pct
FROM customer_canonical_ids;

-- 2. Top clusters with most duplicates
SELECT
    canonical_id,
    COUNT(*)                AS cluster_size,
    MIN(record_id)          AS oldest_record,
    MAX(created_at)         AS latest_seen
FROM customer_canonical_ids
GROUP BY canonical_id
HAVING COUNT(*) > 1
ORDER BY cluster_size DESC
LIMIT 20;

-- 3. Merge customer records to canonical view
-- Use canonical_id as the FK in downstream systems
SELECT
    cid.canonical_id              AS customer_key,
    MAX(c.first_name)             AS first_name,
    MAX(c.last_name)              AS last_name,
    MAX(c.email)                  AS email,
    MAX(c.phone)                  AS phone,
    SUM(o.amount)                 AS lifetime_value,
    COUNT(DISTINCT o.order_id)    AS total_orders,
    MAX(o.order_date)             AS last_order_date
FROM customer_canonical_ids cid
JOIN customers c ON c.record_id = cid.record_id
LEFT JOIN orders o ON o.customer_id = cid.record_id
GROUP BY cid.canonical_id
ORDER BY lifetime_value DESC;

-- 4. Retention engine integration: at-risk canonical customers
SELECT DISTINCT
    cid.canonical_id,
    MAX(c.email)                    AS contact_email,
    MAX(c.first_name)               AS first_name,
    DATEDIFF('day', MAX(o.order_date), CURRENT_DATE) AS days_since_purchase,
    SUM(o.amount)                   AS lifetime_value
FROM customer_canonical_ids cid
JOIN customers c ON c.record_id = cid.record_id AND c.record_id = cid.canonical_id
LEFT JOIN orders o ON o.customer_id = cid.record_id
GROUP BY cid.canonical_id
HAVING days_since_purchase BETWEEN 45 AND 90
   AND lifetime_value > 200
ORDER BY lifetime_value DESC;
