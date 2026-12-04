-- name: latest_snapshot
-- Latest month earned-value status per project with CPI, SPI, EAC and RAG
WITH l AS (SELECT * FROM evm QUALIFY row_number() OVER (PARTITION BY project_id ORDER BY month DESC)=1)
SELECT p.project_id, p.program, p.pm, p.complexity, p.vendor_dependent, p.team_size, p.scope_changes_q1, p.bac_k, l.month,
       round(l.ev_k/l.ac_k,3) AS cpi, round(l.ev_k/l.pv_k,3) AS spi,
       round(p.bac_k/(l.ev_k/l.ac_k),0) AS eac_k, round(p.bac_k/(l.ev_k/l.ac_k)-p.bac_k,0) AS forecast_overrun_k,
       CASE WHEN l.ev_k/l.ac_k<0.90 OR l.ev_k/l.pv_k<0.85 THEN 'Red' WHEN l.ev_k/l.ac_k<0.95 OR l.ev_k/l.pv_k<0.92 THEN 'Amber' ELSE 'Green' END AS rag
FROM l JOIN projects p USING (project_id);

-- name: early_signals
-- Month-3 signals used for early warning
SELECT project_id, round(ev_k/ac_k,3) AS cpi_m3, round(ev_k/pv_k,3) AS spi_m3 FROM evm WHERE month=3;

-- name: program_rollup
SELECT program, count(*) AS projects, round(sum(bac_k)/1000,1) AS budget_m, round(sum(forecast_overrun_k)/1000,2) AS forecast_overrun_m,
       sum((rag='Red')::int) AS red, sum((rag='Amber')::int) AS amber, sum((rag='Green')::int) AS green
FROM snap GROUP BY program ORDER BY forecast_overrun_m DESC;

-- name: overallocation
-- Staff-weeks above 50 hours across all projects (burnout and delivery risk)
WITH w AS (SELECT employee, role, week, sum(hours) AS hrs FROM timesheets GROUP BY ALL)
SELECT role, count(*) AS staff_weeks, sum((hrs>50)::int) AS over_50h, round(100.0*avg((hrs>50)::int),1) AS over_50h_pct, round(avg(hrs),1) AS avg_weekly_hours
FROM w GROUP BY role ORDER BY over_50h_pct DESC;

-- name: effort_by_project
SELECT project_id, round(sum(hours),0) AS hours_logged, count(DISTINCT employee) AS people FROM timesheets GROUP BY project_id;
