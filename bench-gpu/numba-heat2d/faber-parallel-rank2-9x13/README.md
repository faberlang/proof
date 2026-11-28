# Literal rank-two heat2d private-route proof

This side package pins the scenario's rectangular 9×13 field in the kernel
signatures so the verified rank-two private planner receives literal shape
facts. It keeps the scenario recurrence and deterministic initialization; it
is not a replacement for the generic-shape `faber-parallel` candidate, and it
does not claim generic `<size R, size C>` private admission.

The package is intended for direct CPU and the two-endpoint in-process
private-cluster route. The historical route used four CPU threads and two
partitions. The committed result records under
[`../receipts/private-rank2-layout-reuse/`](../receipts/private-rank2-layout-reuse/)
preserve the 0-, 3-, and 4-step outcomes and point to the contemporaneous
rank-two planner receipt. Those outcomes were obtained on the predecessor
package with the same `src/main.fab` bytes; this checkout intentionally does
not rerun a Faber binary or corpus case.

The source hash is `04368621ec72cbc88c0af4fede340f75e2db68a1ea509c00799a62d81f3eaaa5`.
The independent scalar output digests in the receipts identify expected stdout
bytes; the original end-to-end report records the private/direct byte-identity
comparison but did not retain separate raw stdout files.
