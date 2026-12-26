Gate 1 Modeling Revision Directive

The Wave 1 simulations are accepted as exploratory analytical prototypes, but not as validated evidence for architectural selection.

The objective of the next modeling iteration is to determine the feasible design space without privileging any particular processor architecture, memory technology, motherboard form factor, or cooling implementation.

General requirements

- Separate physical laws, manufacturer specifications, empirical measurements, engineering assumptions, and product requirements.
- Document the provenance, units, nominal value, credible range, and uncertainty of every consequential model parameter.
- Externalize configuration parameters from computational implementations.
- Implement sensitivity analysis and uncertainty propagation.
- Include counterfactual cases that challenge existing architectural preferences.
- Compare architectures under equivalent resource constraints and independently optimized configurations.
- Distinguish calculated outputs from assumed or externally supplied values.
- Establish verification tests and empirical calibration cases.
- Report uncertainty alongside quantitative predictions.
- Do not eliminate an architecture solely on the basis of an unvalidated analytical model.

Sim 1: Inference performance

Retain the roofline model as a theoretical performance envelope.

Expand the simulation across prompt lengths, context lengths, quantization formats, compute utilization, memory utilization, operation precision, batching, SRAM capacity, and memory traffic overhead.

Separate matrix arithmetic throughput from attention, reductions, quantization, and other computational primitives.

Compare FPGA and ASIC configurations using specific device capabilities or clearly identified hypothetical resource envelopes.

Include measured CPU, GPU, and existing accelerator baselines.

Evaluate performance across multiple workload-specific acceptance thresholds rather than a single TTFT target.

Sim 3: Board geometry and signal integrity

Replace fixed component placement with a constrained placement search or optimization algorithm.

Permit alternative component orientations, memory-bank arrangements, cooler footprints, VRM layouts, and board dimensions.

Distinguish failure of a particular placement from demonstrated infeasibility.

Derive socket pin requirements from explicit interface and power-domain budgets.

Treat PCB layer counts as uncertain engineering inputs until supported by routing-density analysis or comparable validated board designs.

Replace absolute retimer-distance claims with conditional channel-loss estimates and document all relevant electrical assumptions.

Include existing server motherboards as geometric and electrical reference cases.

Sim 4: Thermal and acoustic modeling

Separate memory technology from cooling architecture, airflow topology, and component placement.

Use documented module power envelopes and measured or bounded thermal resistance parameters.

Evaluate equivalent cooling configurations across competing memory technologies, followed by independently optimized configurations.

Model airflow distribution rather than assuming total chassis airflow reaches every component.

Include additional acoustic sources and calibrate predicted fan behavior against commercially available fan curves.

Correct the inconsistent MRDIMM hotspot treatment between transient and steady-state models.

Correct the ambient-temperature metadata mismatch.

Evaluate sensitivity to ambient temperature, component power, airflow impedance, thermal resistance, and workload duty cycle.

Economic modeling

Do not consume nominal Wave 1 layer counts, cooling requirements, socket pin counts, or performance estimates as established facts.

Propagate their uncertainty into BOM, NRE, pricing, and performance-per-dollar calculations.

Evaluate competing architectures using distributions or bounded scenarios rather than a single nominal outcome.

Research acceptance criterion

The revised models must be capable of identifying conditions under which any candidate architecture becomes preferable, including conditions that contradict conclusions in the original feasibility research.

The purpose of simulation is to discover architectural trade-offs, not to substantiate a predetermined architecture.
