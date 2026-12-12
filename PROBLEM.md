# Intelligent Incident Assignment Prediction

Supervised, multi-class text classification.

## Business problem

A large IT organisation receives about 50,000 incidents a month. Service desk agents and manual rules route them to support groups. In our scenario, 25% go to the wrong group first, which costs triage time, causes reassignments and adds to SLA breaches.

**Objective:** at the moment an incident is created, predict the group that will resolve it, with a confidence score and the top 3 candidates.

- High confidence: assign automatically.
- Low confidence: an agent chooses from the top 3 suggestions.

## Headline success metric

> Auto-assign at least 60% of incidents with at least 95% precision, and send the rest to an agent with the top 3 suggestions.

## Acceptance criteria

Measured on a later time period that the model has not seen.

| Metric | Target |
|---|---|
| Coverage (share auto-assigned) | at least 60% |
| Precision of auto-assigned incidents | at least 95% |
| Overall accuracy | at least 85% |
| Macro precision and macro recall | reported for every group |
| Macro F1 | at least 80% |
| Top-3 accuracy | at least 95% |

## Business KPIs

| KPI | Scenario baseline | Target |
|---|---|---|
| Manually assigned incidents | 100% | at most 40% |
| Correct first assignment | 75% | at least 90% |
| Average assignment time | 10 min | at most 2 min |
| Reassignment rate | 25% | at most 17.5% |
| SLA breach rate | 15% | to be measured against a control group |

These figures are illustrative, not measurements from a real organisation.

## Modelling rules

1. **Label:** `assignment_group`, the group that resolved the incident, not the first one it was sent to.
2. **No leakage:** use only values known at creation. Do not use `initial_assignment_group` or `reassignment_count` as features; they are for measuring the current process.
3. **Time-based split:** train on August to October 2026, test on November 2026.
4. **Privacy:** mask names, emails and phone numbers before using real descriptions.
5. **Group changes:** retrain when groups are added, merged or renamed.

## Approach

Baseline: TF-IDF (Term Frequency – Inverse Document Frequency) with Logistic Regression. Then compare gradient boosting and a transformer model on text plus structured fields.

## Dataset

`data/incidents.csv`: 200,000 synthetic incidents, August to November 2026, 11 assignment groups of uneven size. Recreate it with `python generate_data.py`.

| Column | Meaning | Use |
|---|---|---|
| `number` | Incident ID | identifier |
| `created_at` | Creation time | time split |
| `short_description`, `description` | Caller's text, with some typos and vague tickets | feature |
| `category`, `subcategory`, `configuration_item` | As logged at creation; sometimes wrong or blank | feature |
| `priority`, `location`, `caller_department` | Ticket details | feature |
| `initial_assignment_group` | Where the current process sent it | baseline only |
| `reassignment_count` | Times it was moved | KPI only |
| `assignment_group` | Group that resolved it | **label** |

Because the data is synthetic and built from templates, scores on it do not show how a model would perform on real tickets.
