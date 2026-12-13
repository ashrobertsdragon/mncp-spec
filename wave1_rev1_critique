# Gate 1 Revision 2 Review and Corrective Actions

Revision 2 represents meaningful progress and is accepted as an improved exploratory modeling suite. Architectural downselection remains premature.

## Priority 0: Correct implementation defects

- Correct the case-sensitive SOCAMM2 memory-family selection in `sim_economics.py`.
- Replace string-based architecture detection with explicit typed configuration properties.
- Restrict fan operating speeds to the physical limits of the modeled hardware.
- Report thermally infeasible cases separately rather than assigning fabricated acoustic values.
- Clarify and correct ASIC NRE amortization volume.
- Identify unused configuration parameters and declared sweeps that are not executed.

## Priority 1: Resolve empirical calibration failures

Investigate the approximately threefold overprediction of large-MoE inference performance on EPYC and Xeon reference hardware.

Obtain reproducible benchmark references, including model variant, quantization, context length, batch size, memory population, backend, processor configuration and software version.

Separate architecture-specific execution overhead from general deficiencies in the inference model.

Replace permissive calibration assertions with predefined error tolerances.

Do not use uncalibrated large-MoE performance predictions as established inputs to competitive economic comparisons.

## Priority 2: Complete controlled architecture comparisons

Implement matched comparisons across:

- Memory capacity.
- Aggregate bus width.
- Socket pin budget.
- Power envelope.
- Production volume.
- Numerical precision.
- Workload.
- Cooling architecture.

Include omitted configurations, particularly twelve-channel conventional DDR5 and four-module SOCAMM2 with equivalent compute resources.

Implement the declared model, quantization, prompt-length, context-length and batching sweeps.

## Priority 3: Correct thermal-network limitations

Account for aggregate memory-bank heat transfer and airflow distribution among individual modules.

Validate conservation of energy throughout the thermal network.

Evaluate processor liquid cooling combined with independently ducted DDR5/MRDIMM memory cooling.

Include pump, radiator, heatsink and airflow-obstruction acoustics where applicable.

Report feasibility probability separately from conditional acoustic performance.

## Priority 4: Complete electrical feasibility modeling

Restore DDR5, MRDIMM and LPDDR5X signal-integrity analysis.

Derive explicit multi-rail socket power budgets.

Preserve uncertainty around PCB layer estimates until routing-density analysis or validated comparable designs support tighter bounds.

Implement the planned fabric and power-delivery simulations before committing to a bridge architecture or processor interface.

## Priority 5: Rebuild the competitive economic comparison

Separate recurring manufacturing costs, non-recurring engineering costs, operating expenses and lifetime development-cost recovery.

Compare competing systems using identical models and workload conditions.

Clearly distinguish measured performance from analytical estimates.

Sweep every candidate architecture across equivalent production volumes.

Include barebones pricing, incremental memory expansion, reuse of existing memory, processor replacement and multi-generation total cost of ownership.

Evaluate whether a separate bridge FPGA is necessary, rather than assuming it is an unavoidable platform expense.

## Acceptance criterion

The next revision should establish a defensible range of feasible architectures and identify the evidence required to distinguish between them.

Do not treat Monte Carlo sampling as a substitute for empirical validation, physical resource accounting or controlled experimental design.
