-- PostgreSQL 18.6 / TimescaleDB 2.32.1。停写并完成整库备份及恢复演练后，用 psql 执行一次。
-- 事务内锁定目标表，压缩后复核行数、按主键排序的全字段摘要与实际表空间。
\set ON_ERROR_STOP on
BEGIN;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10min';
SET LOCAL client_min_messages = warning;
CREATE TEMP TABLE ts_targets (
    tbl regclass PRIMARY KEY, ts_col name, segments text, chunk_days int, pk text
) ON COMMIT DROP;
-- 仅对已有数据的时序明细启用。参数依次为表、时间列、分组列、分块天数和主键顺序。
INSERT INTO ts_targets VALUES
('research_scada.fleet_scada_10m','observed_at','file_id',30,'file_id,observed_at'),
('public.turbine_scada_10m','observed_at','turbine_id,file_id',30,'turbine_id,observed_at,file_id'),
('research_nwp.fleet_ecmwf_12z_tiles','issued_at','model',90,'model,issued_at,lead_hour,tile_sha256'),
('research_nwp.fleet_field_hourly','valid_at','archive_sha256,turbine',90,'archive_sha256,turbine,valid_at'),
('research_nwp.fleet_gfs_7d','issued_at','snapshot,grid_lat,grid_lon',90,'snapshot,grid_lat,grid_lon,issued_at,lead_hour'),
('research_nwp.fleet_gfs_d1','valid_at','snapshot,grid_lat,grid_lon',90,'snapshot,grid_lat,grid_lon,valid_at'),
('research_nwp.fleet_gfs_wind_tiles','issued_at','snapshot,grid_lat,grid_lon,radius',90,'snapshot,grid_lat,grid_lon,radius,issued_at,lead_hour'),
('research_nwp.fleet_gefs_ens_stats','issued_at','snapshot,grid_lat,grid_lon',90,'snapshot,grid_lat,grid_lon,issued_at,lead_hour'),
('research_nwp.fleet_ifs_ens_stats','issued_at','snapshot,grid_lat,grid_lon',90,'snapshot,grid_lat,grid_lon,issued_at,lead_hour'),
('research_nwp.fleet_ifs_ens_spatial_3x3','issued_at','snapshot,grid_lat,grid_lon',90,'snapshot,grid_lat,grid_lon,issued_at,lead_hour'),
('research_nwp.fleet_gfs_12z_context','issued_at','snapshot,grid_lat,grid_lon',90,'snapshot,grid_lat,grid_lon,issued_at,lead_hour');

CREATE TEMP TABLE ts_checks (
    tbl regclass, rows_before bigint, rows_after bigint, digest_before text, digest_after text,
    bytes_before bigint, bytes_after bigint, job_id int
) ON COMMIT DROP;

DO $$
DECLARE
    t record;
    check_sql text;
    h1 text;
    h2 text;
    n1 bigint;
    n2 bigint;
    b1 bigint;
    b2 bigint;
    jid int;
    part regclass;
BEGIN
    IF (SELECT extversion FROM pg_extension WHERE extname='timescaledb') IS DISTINCT FROM '2.32.1' THEN
        RAISE EXCEPTION 'Verify the installed TimescaleDB version before running';
    END IF;
    FOR t IN SELECT * FROM ts_targets ORDER BY tbl LOOP
        EXECUTE format('LOCK TABLE %s IN ACCESS EXCLUSIVE MODE', t.tbl);
        check_sql := format(
            'SELECT count(*), encode(sha256(string_agg(sha256(record_send(r)), ''''::bytea ORDER BY %s)), ''hex'') FROM %s r',
            t.pk, t.tbl);
        EXECUTE check_sql INTO n1,h1;
        IF n1 = 0 THEN RAISE EXCEPTION 'Empty table: %', t.tbl; END IF;
        IF EXISTS (SELECT 1 FROM timescaledb_information.hypertables
                   WHERE format('%I.%I',hypertable_schema,hypertable_name)::regclass = t.tbl) THEN
            b1 := hypertable_size(t.tbl);
        ELSE
            b1 := pg_total_relation_size(t.tbl);
            PERFORM create_hypertable(t.tbl, t.ts_col, chunk_time_interval => make_interval(days => t.chunk_days),
                                      create_default_indexes => false, migrate_data => true);
        END IF;
        EXECUTE format('ALTER TABLE %s SET (timescaledb.compress, timescaledb.compress_segmentby=%L, timescaledb.compress_orderby=%L)',
                       t.tbl,t.segments,t.ts_col || ' DESC');
        FOR part IN SELECT show_chunks(t.tbl, older_than => interval '30 days') LOOP
            PERFORM compress_chunk(part);
        END LOOP;
        EXECUTE format('ANALYZE %s',t.tbl);
        EXECUTE check_sql INTO n2,h2;
        b2 := hypertable_size(t.tbl);
        IF n1 <> n2 OR h1 IS DISTINCT FROM h2 OR h2 IS NULL THEN
            RAISE EXCEPTION 'Mismatch after compression: %',t.tbl;
        END IF;
        jid := add_compression_policy(t.tbl, interval '30 days', schedule_interval => interval '1 day');
        INSERT INTO ts_checks VALUES (t.tbl,n1,n2,h1,h2,b1,b2,jid);
        RAISE WARNING '%: % -> % bytes',t.tbl,b1,b2;
    END LOOP;
END $$;
SELECT * FROM ts_checks ORDER BY tbl;
COMMIT;
