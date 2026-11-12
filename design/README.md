# Design documents

One living document per milestone, written while the milestone is being designed and built.
PLAN.md says *what* we do and in what order; these documents say *why* and *how*, and hold the
open questions while they are still open.

| milestone | document | status |
|---|---|---|
| M1 Conventions and core objects | [M1_core_objects.md](M1_core_objects.md) | done (tag `m1`) |
| M2 Reorganize into subpackages | [M2_reorganization.md](M2_reorganization.md) | done (tag `m2`) |
| M2b Restructure the package by use | [M2b_restructure.md](M2b_restructure.md) | done (tag `m2b`) |
| M3 Data contract | [M3_data_contract.md](M3_data_contract.md) | done (tag `m3`; hand-off open) |
| M4 Generative simulator | [M4_generative_simulator.md](M4_generative_simulator.md) | done (tag `m4`) |
| M5 Single-star pipeline | [M5_single_star_pipeline.md](M5_single_star_pipeline.md) | accepted (in progress) |
| M5d Compute: the cluster layer | [M5d_compute.md](M5d_compute.md) | proposed |
| M6 Documentation | [M6_documentation.md](M6_documentation.md) | accepted (M6.0–M6.4 done) |

## Rules
- Open a document at the start of a milestone, before its first task. Name it `Mx_<topic>.md`.
- Every document has these sections: **Status** · **Problems** · **Decisions** · **Open questions** ·
  **Forward constraints** (what later milestones need from this one) · **Log**.
- A decision first appears here with status *proposed*. Once you agree, it becomes *accepted*
  and gets a one-line summary in the PLAN.md Decisions log.
- An open question that blocks a task is resolved here before that task starts.
- Update the document in the same commit as the code it concerns.
- When the milestone closes, set the status to *done* and leave the document in place as the
  record of why the code looks the way it does.
