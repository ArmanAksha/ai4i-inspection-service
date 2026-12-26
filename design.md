# Machine inspection list: service design and decision record

**AI Systems Architecture and MLOps, Assignment 1 (Week 2).** Design only. No model, API or deployment is submitted at this stage.

**Team:** Araylym Zheksembay, Kairkhan Kanapiyev, Arman Akshaganov, Kamila Karbayeva. [Check the Latin spelling of each name against official documents, then delete this note]

| Lead | Name |
|---|---|
| Design | Arman Akshaganov |
| Modelling | Araylym Zheksembay |
| Deployment | Kairkhan Kanapiyev |
| Monitoring | Kamila Karbayeva |

**Recommendation.** Use a scheduled batch job at 08:00, repeated at 09:00 and 10:00. It delivers the first list in an estimated 60 s against a 300 s limit, and it can fail once completely and still deliver on time. The online design also meets the limit, at 170 s, but not after a full failed attempt (340 s).

Each number below is marked **[M]** if we measured it on the dataset, **[D]** if it is a design choice and **[E]** if it is an estimate we still have to check.

# A. Decision and measurable constraints

## Decision

A plant runs 200 machines **[E]**. At the start of the day shift, the **maintenance supervisor** chooses which **10 machines** two technicians will inspect first. Technicians must be sent by **08:05**. They work in parallel at 30 minutes per inspection **[E]**, so inspections start in five rounds: 08:05, 08:35, 09:05, 09:35 and 10:05.

The service recommends a list. The supervisor may replace any machine and records the reason.

## Prediction target

| Item | Definition |
|---|---|
| Target | `Machine failure` = 1, for any cause |
| Unit | One machine in one shift |
| Data cutoff | Readings received by 08:00 |
| Horizon | 08:00 to 16:00 the same day |

The dataset has no timestamps, so the eight-hour horizon is our assumption. We treat each row as one machine's reading at the cutoff and its label as the outcome of that shift.

## Cost of errors

| Error | Consequence | Cost **[E]** |
|---|---|---|
| Missed failure | The machine stops during the shift, the part is scrapped and repair is unplanned | ₸300,000 |
| Unnecessary inspection | 30 technician minutes are lost, and one of only 10 places is used up | ₸15,000 |

If an inspection prevents 60% of the failures it targets **[E]**, it pays for itself when the failure risk is above 15,000 ÷ (0.60 × 300,000) = **8.3%**. A missed failure costs 20 times as much as a wasted visit, so we measure how many failures the list catches.

## Constraints

| # | Constraint | Limit |
|---|---|---|
| R1 | Time from the 08:00 cutoff to a usable list of 10, for 200 machines | ≤ 300 s **[D]** |
| R2 | The same time if one complete attempt fails and is repeated | ≤ 300 s **[D]** |
| R3 | Age of the reading when an inspection starts | ≤ 40 min **[D]** |
| R4 | Recall@10 (share of failing machines that are in the list of 10) | ≥ 0.60 **[D]** |

R3 comes from the dataset documentation: tool wear failures occur at a random point between 200 and 240 minutes of wear. A reading older than 40 minutes could miss that whole window.

## Quality target and baseline

The baseline needs no model: inspect the 10 machines with the highest tool wear. We split the 10,000 rows into five blocks of 2,000 consecutive rows, because neighbouring rows are related. From each block we drew 2,000 simulated shifts of 200 rows.

| Block | Failures | Random list | Tool-wear baseline | Best possible |
|---|---|---|---|---|
| 1 | 52 | 0.05 | 0.30 | 1.00 |
| 2 | 49 | 0.05 | 0.27 | 1.00 |
| 3 | 154 | 0.05 | 0.14 | 0.65 |
| 4 | 45 | 0.05 | 0.33 | 1.00 |
| 5 | 39 | 0.05 | 0.58 | 1.00 |
| **Mean recall@10 [M]** | | **0.05** | **0.33** | **0.93** |

**Target:** mean recall@10 of at least **0.60** when each block is held out once, and no block below its baseline. Block 3 has so many failures that 10 inspections cannot cover them, so we report every block as well as the mean.

We ran one throwaway random forest to check that 0.60 is reachable. It averaged 0.70 **[M]**. This is not a project result. Because this check used all five blocks, the target is not independent of the data.

# B. Data flow and interfaces

## Dataset

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, CC BY 4.0 [1]. It is **synthetic**. One record describes one product being machined: the process readings, the tool wear and whether the process failed. It has 10,000 rows, no missing values and 339 failures, or 3.39% **[M]**.

| Used as input | Not used as input | Reason |
|---|---|---|
| Type (L, M, H) | `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Recorded with the failure |
| Air and process temperature | `Machine failure` | The target |
| Rotational speed, torque | `UDI`, `Product ID` | Identifiers. The Product ID prefix repeats Type |
| Tool wear | | |

**Leakage risk.** `HDF` (heat dissipation failure) says that a failure happened and why. It is unknown at 08:00. The five flags together mark 330 of the 339 failures **[M]**, so a model given them would look excellent in testing and be useless in the plant.

**Label quality.** Nine failures have no cause flag, and 18 rows have a cause flag but no recorded failure **[M]**. We keep `Machine failure` as recorded and do not rebuild it from the flags.

## Batch path

![Batch path from schedule to action](diagrams/batch.png)

## Online path

![Online path from request to action](diagrams/online.png)

Later batch runs follow the same path and rank only the machines not yet inspected.

## Responsibilities

| Inside the service (our team) | Outside the service |
|---|---|
| Checking the age and range of readings | Sensors, gateway and historian: plant automation team |
| Scoring, ranking and publishing the list | Choice of machines and any override: supervisor |
| Decision log and alerts | Inspection, repair and the maintenance log: technicians |

## Data contract

Both designs use the same record. In batch it is one row of the snapshot. Online it is the body of `POST /v1/predict`.

| Input field | Type | Unit | Accepted values |
|---|---|---|---|
| `machine_id` | string | | One of the 200 registered IDs |
| `observed_at` | string, ISO 8601 with offset | | From 5 min before the cutoff up to the cutoff |
| `product_type` | string | | `L`, `M`, `H` |
| `air_temperature_k` | float | K | 290 to 310 |
| `process_temperature_k` | float | K | 300 to 320 |
| `rotational_speed_rpm` | integer | rpm | 1,000 to 3,000 |
| `torque_nm` | float | Nm | 0 to 100 |
| `tool_wear_min` | integer | min | 0 to 300 |

The numeric limits are slightly wider than the ranges in the dataset.

| Output field | Type | Meaning |
|---|---|---|
| `machine_id` | string | Copied from the input |
| `status` | string | `SCORED` or `INVALID_INPUT` |
| `risk_score` | float, 0 to 1, or null | Estimated risk of failure by 16:00 |
| `rank` | integer or null | Position among the scored machines |
| `selected` | boolean | True for the top 10 |
| `observed_at`, `scored_at`, `valid_until` | string, ISO 8601 with offset | Reading time, scoring time and list expiry |
| `model_version` | string | Model that produced the score |

**Example input.** The readings are dataset row UDI 70, which did fail. The machine ID and times are invented.

```json
{
  "machine_id": "M-070",
  "observed_at": "2027-01-18T07:58:30+05:00",
  "product_type": "L",
  "air_temperature_k": 298.9,
  "process_temperature_k": 309.0,
  "rotational_speed_rpm": 1410,
  "torque_nm": 65.7,
  "tool_wear_min": 191
}
```

**Matching output.** The score and rank are illustrative, since no model has been trained for the project.

```json
{
  "machine_id": "M-070",
  "status": "SCORED",
  "risk_score": 0.91,
  "rank": 1,
  "selected": true,
  "observed_at": "2027-01-18T07:58:30+05:00",
  "scored_at": "2027-01-18T08:00:50+05:00",
  "valid_until": "2027-01-18T09:05:00+05:00",
  "model_version": "inspection-0.1.0"
}
```

**Delivery.**

- **Batch** writes all 200 records to a dated JSON file and shows the top 10 on the list page.
- **Online** returns one record per call as an HTTP 200 response, with `rank` null and `selected` false. The list builder fills both after the last reply, then shows the same page.

## Validation and failure response

**Check.** `observed_at` must be no more than 5 minutes before the cutoff and not after it. A 07:55 reading passes and a 07:54 reading fails.

| Result | Response | Who takes over |
|---|---|---|
| 1 to 10 machines fail | They get `INVALID_INPUT` with a null score (HTTP 422 online). They appear under "Not scored, check manually", never as low risk | Supervisor decides whether to visit them |
| More than 10 fail (5%) | No list is published. The page shows `STOPPED_STALE_INPUT` and an alert is sent | Supervisor uses the tool-wear list from the machine displays. The automation team restores the feed |
| No list by 08:03 | An alert is sent | Same as above |

# C. Architecture decision record

**Status:** proposed. **Decision:** scheduled batch, with hourly refreshes while inspections are under way.

## Delivery time for 200 machines

Both designs start at 08:00, so there is no waiting time before the trigger. All times are estimates **[E]**.

| Design | Calculation | Total | R1: ≤ 300 s |
|---|---|---|---|
| **Batch** | 30 s start + 15 s load and validate + 5 s score + 10 s rank and publish | **60 s** | Yes |
| **Online** | 200 sequential calls × 0.8 s + 10 s rank and show | **170 s** | Yes |

One online call takes 0.5 s to read the gateway, 0.2 s on the network and 0.1 s to validate and score. We assume the gateway serves one read at a time.

If the whole attempt fails at the last moment and is repeated, batch takes 2 × 60 = **120 s** and online takes 2 × 170 = **340 s**. Only batch meets R2.

## Data freshness when the user acts

A reading may already be 5 minutes old at the cutoff, so 5 minutes are added in every case.

| Design | Oldest reading at 08:05 | Oldest reading in any round | R3: ≤ 40 min |
|---|---|---|---|
| Batch, 08:00 only | 10 min | 125 + 5 = 130 min (10:05) | No |
| **Batch, 08:00, 09:00 and 10:00** | 10 min | 35 + 5 = **40 min** (08:35 and 09:35) | Yes, with no margin |
| Online, requested once at 08:00 | 10 min | 125 + 5 = 130 min (10:05) | No |
| Online, requested 5 min before each round | 10 min | 5 + 5 = **10 min** | Yes |

Online is fresher only if someone requests a new list before each round.

## Operational trade-off: reliability

- **Online** needs the API and the gateway to work whenever a list is requested. Five lists mean 5 × 200 = 1,000 gateway reads per shift. If the API is down at 08:35, the supervisor cannot get a new list.
- **Batch** needs three runs of about 60 s. If the 09:00 run fails, the 08:00 list stays on the page until it expires at 09:05. That leaves time for a repeat run before the 09:05 round.

For the supervisor, a batch fault usually means an older list. An online fault means no new list.

## Why batch

| Constraint | Batch with refreshes | Online before each round |
|---|---|---|
| R1 delivery ≤ 300 s | 60 s, met | 170 s, met |
| R2 one failed attempt ≤ 300 s | 120 s, met | 340 s, **not met** |
| R3 reading age ≤ 40 min | 40 min, met | 10 min, met |
| R4 recall@10 ≥ 0.60 | To be tested | To be tested, same model |

The supervisor needs all 200 machines ranked together at a known time. That suits one scheduled job. Online wins on freshness, but the decision does not need readings newer than 40 minutes.

## Main drawback and how we manage it

Batch cannot see a change between runs. A machine that becomes risky at 09:02 is not ranked again until 10:00. We manage this in three ways:

- The 09:00 and 10:00 runs re-rank the machines not yet inspected.
- The page shows the reading time and hides a list after `valid_until`.
- Before starting work, the technician compares the machine display with the listed readings. If tool wear has passed 200 minutes on an unlisted machine nearby, the technician tells the supervisor.

## When we would reconsider

We will replay historian readings from the first 20 shifts of a pilot. We will reopen this decision if **more than 10% of failures** occur on machines that would have entered the top 10 between two hourly runs, but were not on the published list.

Online would then also have to meet R2, which means a full list in 150 s or less. If the gateway could serve four reads at once without slowing down, the list would take (200 ÷ 4) × 0.8 + 10 = **50 s**, and 100 s with one repeat. A load test must confirm this first.

# Limits of this design

- The data is synthetic and has no machine history, so it cannot show how early a failure becomes visible.
- Plant size, costs, prevention rate and step times are assumptions. The first to check are the 0.5 s gateway read and the 30 s job start, because the timing comparison depends on them.

# References

1. AI4I 2020 Predictive Maintenance Dataset. (2020). UCI Machine Learning Repository. <https://doi.org/10.24432/C5HS5C>. Licence: CC BY 4.0.
2. QAIRU. Assignment 1, AI Service Design. AI Systems Architecture and MLOps, 2026–2027.

Measured figures can be reproduced with `analysis/data_checks.py` and `analysis/feasibility.py`. The use of generative AI is declared in `AI_DECLARATION.md`.
