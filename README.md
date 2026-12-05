# PMO portfolio health: where is the money at risk?

> **[Open the live dashboard](https://devk-stack.github.io/PMO-portfolio-health/dashboard.html)** · [Excel models](excel/) · [Charts](charts/)

![Key chart](charts/01_rag_status.png)

> **Simulated data:** all figures in this project are generated for demonstration and clearly do not describe a real organization.

## The answer
**52 of 200 projects are red and the portfolio forecasts a $64.4M cost overrun (5.8%) on $1110M of budget.** Commercial Analytics carries the most overrun ($16.2M).

## Charts

![01 rag status](charts/01_rag_status.png)

![02 cpi spi](charts/02_cpi_spi.png)

![03 program overrun](charts/03_program_overrun.png)

![04 early warning drivers](charts/04_early_warning_drivers.png)

![05 overallocation](charts/05_overallocation.png)

_Interactive dashboard: download `dashboard.html` and open it in any browser (GitHub shows HTML files as code, not as a page)._

## What we found
1. **Status:** 52 red, 60 amber, 88 green (red = CPI < 0.90 or SPI < 0.85).
2. **Ten projects** account for $21.1M, 26% of the positive forecast overrun.
3. **Early warning:** by month 3 the model reaches AUC 0.96 versus 0.98 for the naive rule 'flag low CPI'; reviewing the top 20% of projects covers 69% of eventual overruns (27% of projects overrun by >10%). The simple CPI rule is as good, so use the rule.
4. **Capacity risk:** Analysts exceed 50 hours in 2% of staff-weeks across 149,581 timesheet rows.

## What we recommend
- Run recovery reviews on the ten largest forecast overruns first.

> **[Open the live dashboard](https://devk-stack.github.io/PMO-portfolio-health/dashboard.html)** · [Excel models](excel/) · [Charts](charts/)

![Key chart](charts/01_rag_status.png)
- Use the month-3 early-warning list to intervene before overruns lock in.
- Rebalance staffing where over-50-hour weeks concentrate.

> **Data note:** Simulated. Drivers of overrun were built into the generator, so the model result shows the method works, not what drives real overruns.

## How we got there
1. Generate a reproducible simulated portfolio (`generate_data.py`).
2. Compute CPI, SPI, EAC and RAG per project with SQL window functions (DuckDB).
3. Roll up by program and analyse timesheets for over-allocation.
4. Train a random-forest early-warning model on month-3 signals with 5-fold CV (see `ML_EXPLAINED.md`).

**Data:** SIMULATED PMO data: 200 projects, 2,400 monthly earned-value reports, ~150k timesheet rows (generate_data.py, seed 7)

## What is in this folder
| File | Purpose |
|---|---|
| `generate_data.py` | Builds the simulated data |
| `analysis.py` | Pipeline |
| `queries.sql` | SQL (EVM, rollups, over-allocation) |
| `ML_EXPLAINED.md` | Plain-English guide + interview Q&A |
| `dashboard.html` | Interactive dashboard |
| `charts/` | Five charts |
| `excel/` | Formula dashboard + native PivotTables |
| `data/` | Inputs and outputs |

## Reproduce
```bash
pip install pandas numpy scikit-learn matplotlib plotly xlsxwriter duckdb
python generate_data.py && python analysis.py
```
