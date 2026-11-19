# Workload memory and time guard

Status: **the pressure guard's record.** The numbers it enforces are stated once in
[COMPUTE.md](COMPUTE.md) (ceiling `min(physical/3, 8 GiB)`, wall `<= 6 h`, declared work items,
declared threads, `--gpu-mib` for the accelerator); this page explains why the guard exists and
what it refuses, and defers to that table for the values.

`scripts/run_bounded.py` keeps the original readback-verified Windows aggregate
Job commit ceiling and kill-on-close, finite wall budget and exclusive durable
receipt. The child still enforces the declared work count. No unlimited-memory
option exists. Limits cannot exceed min(physical RAM / 3, 8 GiB).

V-010 adds a system-pressure candidate. It uses Windows
[GetPerformanceInfo](https://learn.microsoft.com/en-us/windows/win32/api/psapi/nf-psapi-getperformanceinfo)
and its [page counters](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-performance_information),
converted to bytes. These describe system commit and physical memory, rather
than an incidental nested Job's counters. Current system commit is distinct from
the historical peak Job accounting discussed in V-004.

The current conservative policy stops when system commit reaches 90% of the current
OS commit limit, or when admitting the full configured Job ceiling would reach it:

- `commit_bytes >= commit_limit * 9 // 10`.
- `commit_bytes + reserved_job_bytes >= commit_limit * 9 // 10`.

It also requires at least min(2 GiB, physical / 8) available physical memory, and the
Job ceiling itself may not exceed min(physical RAM / 3, 8 GiB). Before V-040 the stop
line was the lower of that commit line and physical memory minus
min(2 GiB, physical / 8); on this page-file host that resolved to 31.4 GB and parked
runs the exhaustible commit budget would have admitted. The physical term now gates
availability only, so a page-file host's steady-state commit charge is not treated as
this job's risk. Historical stop points quoted in the receipts and evidence below keep
their original values.
Admission checks headroom for the full configured Job ceiling. While the child
runs, system counters are polled every .2 seconds, independent of snapshot/log
cadence. A pressure stop writes `memory_pressure` / exit125 before terminating
the complete owned Job. Counter-query failures fail closed. There is no env or
CLI opt-out and no automatic restart. It never kills another owner's processes.

The supervisor records/exports its source hash and guard identity. The streaming
worker and longer-run admission require those identities to match the archived
runner and resource probe. An older supervisor or pre-guard resource receipt
cannot admit a current longer study.

**V-010 is verified and CLOSED on the named gates below.** Before-change synthetic-pressure
admission failed as expected: the child started. The new real OS reader refused
a launch at 32,116,695,040 B commit against a 31,368,351,744 B stop point, with
the native cap armed and no child created. That first parked test harness did
not run tests; its historical partial evidence remains in
`docs/evidence/v010-admission-only/scope.json`.

A real admitted window later opened. Five pressure/OS-counter/policy tests,
five original native allocation/wall/identity regressions and three strengthened
stream-admission tests all passed. Pressure and counter failure killed actual
child/grandchild processes, including venv launcher/worker PIDs. No host-scale
allocation was used. Source identities and raw receipts/logs are in
`docs/evidence/v010/scope.json`. The guard was not bypassed or relaxed.

The old streaming square characterization remains historical evidence of its
exact source catalogue. Use a fresh output/receipt to
re-profile the changed catalogue before longer learning. A pressure park is not
a crash, completed learning run or accuracy gate. Preserve its receipt/logs.

The runner also sets one-thread OMP/MKL/OpenBLAS defaults in the child environment
before launch, overriding inherited host settings and recording them in the
receipt. `--threads N` declares a different count: the default of one exists so CPU
timings stay comparable with published receipts, not to cap throughput. Setting Torch threads after import did not prevent an OpenBLAS import
allocation failure (V-012). The repaired same512MiB recovery harness passes7
cases; the live child tripwire verifies host8 becomes child1 before imports.
Native resources6/pressure5/admission4 also pass on the changed runner, with
committed-source scope in `docs/evidence/v012/scope.json`. This CPU policy does
not replace the native ceiling or the OS pressure guard.
