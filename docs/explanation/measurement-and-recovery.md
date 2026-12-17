# Measurement and recovery

## Reusing measurements of an unchanged suite

At a phase end, Testuary normally measures the suites, reduces them and
selects one. When the coverage phase or the mutation phase ends with exactly
the suite it started from, Testuary can take over the measurements it
inherited instead. This needs the same suite bytes, the same measurement
setup (the version of the target, the set of mutants and how kills are
attributed to tests), and complete measurements that
belong to those bytes. Whether they belong is checked per file: the inherited
per-test coverage must carry the hash of the previous phase's delivered suite
itself. That holds when the previous phase handed on its reduced suite, its
combined suite or the suite its loop's model wrote. It does not hold when
the starter phase handed on a single starter suite, whose record keeps no
per-test coverage under the delivered suite's name, and such phases take the
normal path. Reuse covers two cases: the goal was already met when the phase
started, or the model ran but changed nothing. The model's usage is still
reported. The phase archive then holds the files a measuring phase's
phase end writes. Each matrix, such as the kill matrix that records which test
killed which mutant, is a byte-for-byte copy of the inherited phase's final
matrix, the validity records are written for the delivered suite's bytes, and
its `consolidation_record.json` names `inherited` as the chosen suite, with
the source phase and the copied files. Any difference takes the normal path,
including a measurement over a selection of mutants where all mutants are
required. `phase_end_evidence_reuse = false` in `[coverage]` measures an
unchanged suite again.

## Mutation scores

Every mutation score Testuary reports is measured: the mutants run against
the suite on its own, so the score is exact for that suite. This holds for
each starter suite, the reduced suite at every phase end, a repaired suite
and the delivered suite.

## Resuming with changed settings

A run continued with `--resume` keeps the measurement settings it started
with. The resume compares the mutation engine, its mutation operators (the
full catalogue or a selective catalogue) and when it switches between them,
the timeout rules, the reverse-order note (`report_reverse_order_failures`),
the suite reduction's settings and, for the starter suites,
`failing_test_cleanup_rounds`. When one of them differs from the run's
record, the resume is refused before any work, and the message names the
changed settings. A phase of a run that an earlier version made with no
mutation at the starter and coverage phase ends, or with only the first
killing test of each mutant, is refused the same way. The lint and timing
settings are not compared. A resume adds the lint findings and the suite
timing that the run requests and a phase's record lacks, when the tests
directory still holds the suite that phase delivered.
The worker count and the distributor are not compared: they change how long
a measurement takes, not its verdicts. To measure with other settings, start
a new run in an empty run directory. A run directory whose records lack these
settings cannot be resumed.

## Tests removed after a failing measurement

A suite can pass its normal run, the run of its tests without a measurement
tool, and still fail under a measurement tool. A test that passes in the
normal build can crash in the mutation tool's build, for example, or fail only
while the coverage tool traces it. At the places below, Testuary removes the
tests the failure names and measures the suite again.

The removal acts only where no model is active:

- In the starter phase: the coverage probe of a new starter suite, each
  starter suite's per-test evidence run and mutation measurement, and a
  starter suite that reaches the best scores, measured once under the
  delivered suite's name before the selection.
- At a phase end: the merged suite's coverage run and mutation measurement,
  and the inherited suite's when it is measured again.
- At a phase end with exactly two candidates, the coverage run and mutation
  measurement of the second one alone: the phase's own suite at a coverage
  or mutation phase end, and the second of exactly two passing starter
  suites at the starter phase's end.

Everywhere else a failing measurement keeps its own handling and removes no
test. This covers the acceptance run of the chosen starter suite, the reduced suite, the per-test evidence run of a
phase end's candidate or merged suite, which is then scored on its coverage
run, the repair trials, the timing runs, the measurement the mutation phase
starts from, the loops and each phase's measurement of the suite it
delivered.

After a removal, the changed suite runs its normal run again and then every
measurement its later steps read, so that a selection and the numbers it
records describe the suite delivered. No number measured before the removal
is kept for the changed suite, an inherited kill matrix included. When a new
measurement fails and names tests, the next round removes them.
`failing_test_cleanup_rounds` in [`[starter]`](../reference/settings.md#starter)
bounds the rounds for each suite at each place. A name the suite does not
hold is recorded and removes nothing. When a named case of a test cannot be
removed alone, its whole test is removed, and the record says why.

Nothing is removed when the failing measurement names no test, when it reached
its time limit or when the rounds are spent. Nothing is removed either when a
merged suite's coverage matrix cannot be read. The suite then takes the path
of any suite whose measurement fails, and so does a suite that a removal
leaves without a test or whose normal run fails after a removal. A starter
suite at its probe, its evidence run or its own mutation measurement is not
fully measured and leaves the starter suites, as
[Starter suites](../reference/result-files.md#starter-suites) describes. A
starter suite measured under the delivered suite's name and a phase end's
suite are left out of the selection, which chooses only among suites that
pass with complete numbers. The record names the place, the measurement and
the cause. When the mutation tool measures no starter suite at all, nothing is
removed either: every suite stays, and the starter suites have no mutation
score.

Each round writes one entry, with the place, the measurement and the removed
tests. [Starter suites](../reference/result-files.md#starter-suites) and
[Phase records](../reference/result-files.md#phase-records) describe where
the entries, the changed suites and their validity records are kept. A run in
which no measurement fails after a passing normal run removes no test and
writes no entry.

## Mutation measurements cut by their time limit

Every mutation measurement has a time limit, `measurement_timeout_seconds` in
`[mutation]`. A measurement that reaches it
usually ends with some mutants untested: they have no result. Testuary counts each
untested mutant as not killed, so the score is the killed mutants over all
mutants, the untested ones included. Such a score is a lower bound: the
suite's score over every mutant is at least as high.

In the mutation phase, a measurement cut this way gives the lower bound as its
score. The loop judges the best suite so far, whether a measurement improved
and whether the goal is reached by that score, so a cut measurement reaches
`goal` only when the killed mutants alone reach it. The loop's reply
to the model counts the untested mutants in the score's total and says that
the measurement reached its time limit, how many mutants were not tested and
that they count as not killed.

When a phase end's mutation measurement of the suite it delivers reaches
the time limit, the phase's measurement reports no mutation score, and the
phase is recorded as failed. Its suite is handed on, and when no later
phase measures the suite, the run's result reports no score either. The
lower bound is recorded beside it, as [Phase records](../reference/result-files.md#phase-records)
describes.

Every time limit a run reaches is a warning in the run's summary, which names
the setting and its value: the mutation measurement's
`measurement_timeout_seconds` and a test run's `suite_run_timeout_seconds`.
The end-of-run summary prints
each as a warning line, and the run's log has a line for each. [Repetitions and their summaries](../reference/result-files.md#repetitions-and-their-summaries)
describes the entries.

When measurements reach the limit, raise `measurement_timeout_seconds`. On a
cluster, slow shared storage is a common cause, which
[Node-local storage for the mutation engine](../guide/cluster.md#node-local-storage-for-the-mutation-engine)
addresses.

## Where measurements run

Testuary measures in private copies of the project, never in the project
itself. Each measurement prepares a copy, and a mutation session keeps one
copy for all its measurements. A Python test suite kept
outside the project on the same drive is copied with it, below their shared
directory, so that paths between them keep their shape. Paths in a run's output
are written back as the original project's, so the model and the results name
the files the user knows.

Python runs keep one bytecode store per run and work area. A later copy
reuses the modules an earlier copy compiled, as a run inside the project
reuses its own cache, and the store is removed when the run ends. Preparing
the copies, filling their bytecode store and closing them is reported apart,
as `time_preparation_s`, so the test, coverage and mutation times measure the
work itself.

## Several tool calls in one answer

A model answer can ask for several tools at once, even when the request asks
for one call per answer. The coverage phase and the mutation phase run them one
after another, in the order of the answer, and return the results in that
order, so several edits in one answer each build on the one before.
