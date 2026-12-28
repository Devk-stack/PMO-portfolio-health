# The machine-learning part, in plain English

> **All data here is simulated.** Relationships between project traits and overruns were built into the simulator, so the model "finding" them demonstrates the *method*, not a real-world discovery.

## Question
Can we spot, by month 3, which projects will overrun their budget by more than 10%, early enough to intervene?

## Inputs (features) known by month 3
Cost and schedule performance (CPI, SPI at month 3), complexity (1-5), vendor dependence, team size, scope changes in Q1.

## Model
A **random forest**: hundreds of decision trees vote, each on a random slice of the data. It handles non-linear effects and interactions without much tuning.

## How it is tested
**5-fold cross-validation** with **AUC**. We also compare with a naive rule: "flag if month-3 CPI < 1". If the model does not beat the rule, it is not worth the complexity.

## From score to action
Flag the top 20% highest-risk projects and measure how many of the eventual overruns that review list captures.

## Questions and limits
**What are CPI and SPI?** Cost Performance Index = earned value / actual cost; Schedule Performance Index = earned value / planned value. Below 1 is behind.
**What is EAC?** Estimate at completion = budget / CPI, the cost if current efficiency continues.
**Why a random forest?** Robust, few assumptions, and gives feature importance.
**Limits?** Simulated data; real projects need history, and the model should support, not replace, PM judgement.
