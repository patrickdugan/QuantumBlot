# Grover MCP: context-bundle search for QuantumBlot

**Status:** design note. No implementation, simulation, QPU booking, or private corpus upload.

## The original idea, with a concrete task

[QCTX](../../README_qctx.md) uses Fourier-style fingerprints for text. The earlier QuantumBlot prototype did not feed corpus data into its quantum registers, and the [classical QB-COMPACT-02 study](https://github.com/patrickdugan/QuantumBlot/blob/373f250fa58c30d46fcd68998a13ed1240f84d27/experiments/qb_compact02/README.md) found that a PCA screen sped up retrieval on planted structure but not on dense random vectors or digits. This experiment uses [PocketTl0n’s budgeted evidence-selection setting](https://github.com/MoralityLabAI/HybridTRMLDT/blob/963816b83f343c6469adc1cfe0d6bd64184a0e25/MCP/PocketTl0n/PTL05_REPORT.md) to make the original coarse/fine idea testable.

The classical retriever proposes a shortlist. The coarse choices are the evidence requirements to cover; fine choices are which snippets to retain. A bundle can beat a list of individually strong hits by covering a missing requirement without duplicating what is already present. Candidate combinations need not be stored as rows: 32 snippets already give 906,192 six-snippet bundles.

## Minimal tool contract

- Input: a frozen shortlist of synthetic snippet IDs, source groups, integer token costs, evidence-coverage masks, requested bundle size, minimum source count, and token budget. Semantic judgment happens upstream, not inside the oracle. The first fixture uses 8–12 snippets; the 32-item case illustrates combinatorial scale, not a hardware target.
- Output: selected snippet IDs plus a classical receipt for exact cost, coverage and source diversity. The caller fetches text only after that receipt passes. Return `no_verified_candidate` for exhausted search unless an exact classical solver certifies infeasibility.
- The MCP call dispatches the job; it is not the quantum oracle. The quantum circuit can mark only a fixed, coherently evaluable predicate. Require canonical distinct indices, handle invalid encodings, and account for preparation and uncomputation. No remote calls, document fetches, live tools, or model judgments inside the circuit.

## Separate the two hypotheses

1. **Fourier/context:** Compare the same classical selector with and without coarse/fine spectral features at equal shortlist and token budgets. Use classical evaluation of the same transform as the control. Test whether the representation improves coverage or reduces redundancy on new fixtures. Do not assume a QFT is required. Charge any preparation and inverse transform; check that the measured statistic depends on the input rather than on a fixed initialization.
2. **Grover/search:** Freeze the same features and candidate predicate for both backends. Compare exhaustive enumeration for exact labels, a practical classical bitset or constraint solver, and an ideal simulation of amplitude amplification. The square-root bound counts oracle queries under its access model, not end-to-end time. Charge oracle construction, data access, preparation, uncomputation, shots, and final classical checking. Report one-off and reusable setup costs separately.

## First decision

Use small synthetic cases with a unique valid bundle, many valid bundles, no valid bundle, duplicated snippets, and misleading high-ranked evidence. Verify accepted bundles exactly. Record median and p95 time to first verified bundle, success under equal budgets, coverage at equal context length, and compilation resources.

Only consider a separately authorized hardware demo if the predicate is correct and the compiled/noisy simulation has a measurable margin at a capped cost. A toy demo establishes interoperability and correctness, not an advantage over the classical backend. Keep a negative timing result. Do not proceed to full-corpus loading or private data.

Reference: [Brassard et al., *Quantum Amplitude Amplification and Estimation*](https://arxiv.org/abs/quant-ph/0005055).
