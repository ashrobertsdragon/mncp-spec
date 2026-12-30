# Modular Neural Compute Platform (MNCP)

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

*Conceptual Product Specification*

See also: [architecture-v0.1.md](architecture-v0.1.md) for the v0.1 system, hardware, and Universal Neural Compute Protocol (UNCP) architecture.

## 1. Product Overview

An open-standard, modular, host-attached neural processing peripheral designed primarily for local AI inference. The platform combines the dedicated computational capabilities and high-capacity memory of an AI accelerator with the modularity, serviceability, and commodity hardware ecosystem of a conventional desktop computer—using off-the-shelf PC cases, ATX power supplies, and PC cooling.

Rather than treating AI accelerators as disposable, monolithic cards or building a full standalone networked computer inside the box, the platform operates as a **dumb, host-attached compute peripheral** behind a **universal wire-level protocol**. Processing, memory, connectivity, power delivery, and cooling remain independently upgradeable, while an onboard **Bridge Controller** translates the universal host protocol to the installed neural processor.

## 2. Design Philosophy

- Memory capacity prioritized alongside computational performance.
- Aggregate memory bandwidth achieved through parallelism rather than reliance on specialized high-speed memory.
- Commodity PC ecosystem components (cases, ATX PSUs, cooling, memory) wherever technically and economically feasible.
- Zero general-purpose operating system on the peripheral ("dumb peripheral" model) to minimize firmware, OS, and software maintenance burden.
- Universal, vendor-neutral wire-level host protocol with baseboard-side protocol translation.
- Independent component upgrade and replacement cycles.
- Long-term platform compatibility across processor generations.
- Open hardware standards and open-source host software interfaces.
- No mandatory cloud connectivity or subscription services.
- Designed for personal, enthusiast, research, and small-business AI workloads.

## 3. Neural Processing Unit

- Socketed or modular, user-replaceable neural processing unit (NPU).
- Dedicated tensor and matrix computation architecture.
- Hardware acceleration for common floating-point, integer, and quantized numerical formats.
- Optimized for transformer-based architectures (including Mixture-of-Experts and long-context inference) and other neural network workloads.
- Integrated multichannel memory controllers directly attached to local replaceable memory.
- On-package or on-die high-speed cache.
- Dynamic power and frequency management.
- Chiplet-based processor packaging or FPGA-based compute modules where economically advantageous.
- Decoupled from the host wire protocol: protocol translation is handled on the baseboard by the Bridge Controller, enabling diverse NPU architectures and third-party silicon to plug into the ecosystem.
- Minimal silicon dedicated to functionality unrelated to neural computation.

## 4. Processor Interface

- Standardized, reusable land grid array (LGA) socket or modular compute-carrier interface.
- Compatibility across multiple processor architectures and semiconductor fabrication generations.
- Defined electrical, thermal, mechanical, and internal bridge-to-NPU fabric specifications.
- Support for multiple processor performance and power-consumption tiers.
- Baseboard translation-profile support for compatible future processors.
- Interface lifecycle primarily determined by memory standards and electrical requirements rather than processor lithography.

## 5. Peripheral Baseboard

- Conventional ATX or E-ATX desktop motherboard form factor.
- Standard PC case mounting points, rear I/O shield geometry, and ATX power headers.
- Direct-to-NPU parallel memory routing (supporting independent interleaved channels without routing inference memory traffic through the Bridge Controller).
- Integrated processor and memory voltage regulation and power distribution.
- **Onboard Bridge Controller:**
  - Terminates the external host link (CopprLink / USB4).
  - Exposes the `UNCP-W1` session/slot bootstrap, request-slot execution, and region-registered DMA engine defined by [uncp-v1.0.md](uncp-v1.0.md).
  - Translates universal protocol commands and graphs to the installed NPU using loadable translation profiles.
  - Manages ATX standby wake (`5VSB` / `PS_ON#`), power sequencing, hardware telemetry, and thermal/fault protection.
- Updateable baseboard and bridge firmware flash.
- Standardized PC cooling assembly mounting.
- Rear I/O panel dedicated to external host connectivity and diagnostic indicators (no display or general-purpose host I/O required).

## 6. Memory Architecture

- Commodity, user-replaceable memory rather than mandatory soldered GDDR or HBM.
- Support for standard **DDR5 DIMM / RDIMM / MRDIMM** and/or **JEDEC SOCAMM2 / LPCAMM2** modular memory.
- Highly parallel, independently addressable memory channels directly attached to the NPU.
- Configurable memory capacity based on user requirements.
- Progressive memory expansion without processor or baseboard replacement.
- Interleaved memory access to maximize aggregate bandwidth.
- Support for error-correcting memory (ECC) where practical.
- Dedicated accelerator memory independent of host system memory.
- Memory management optimized for model weights, attention KV-caches, and intermediate computation.

## 7. Host Connectivity

- **Primary (Preferred): PCI-SIG CopprLink** external native PCIe 5.0/6.0 copper connectivity (up to x16 lanes) for low-latency, high-bandwidth direct memory access (DMA) from desktop hosts via a standard PCIe Host Bus Adapter (HBA) or native CopprLink port.
- **Secondary: USB4** (with Thunderbolt 4/5 PCIe tunneling compatibility) for laptops and hosts without CopprLink.
- Transport-agnostic command framing to allow future alternate transports where host OS PCIe/DMA restrictions apply.
- Direct memory access for efficient model weight and tensor transfers; inference execution remains local to the peripheral once weights are loaded.
- Automatic host-link power coordination (waking and sleeping the ATX PSU with the host link).
- Modular or replaceable rear I/O link stage where practical.

## 8. Operating Model

**Host-Attached Dumb Peripheral**

The platform operates exclusively as a directly attached neural compute peripheral controlled by a host computer.

- The host computer runs the user-facing operating system, model loaders, tokenizers, RAG pipelines, and OpenAI-compatible or application APIs.
- Models and computational graphs are submitted over the external link; all inference memory traffic stays local between the NPU and its dedicated memory array.
- The peripheral runs **no embedded general-purpose OS**, no onboard networking stack, and no local user-managed API server.
- Optional host-enumerated pass-through M.2 NVMe storage may be included on the baseboard's PCIe switch for direct peer-to-peer DMA model loading without introducing an onboard OS.

## 9. Power Delivery

- Off-the-shelf, standardized ATX / EPS 12V desktop power supply (24-pin ATX + EPS 12V / 12V-2x6).
- Baseboard-integrated voltage regulation (VRM) for NPU, memory, and Bridge Controller.
- Support for multiple processor power envelopes.
- Bridge-supervised `5VSB` standby, `PS_ON#` host-wake, and power sequencing.
- Dynamic power management based on workload and low-power idle/standby states.
- Electrical protection and hardware fault monitoring reported via protocol telemetry.
- User-replaceable off-the-shelf power supply.

## 10. Thermal Management

- Compatibility with off-the-shelf desktop PC air and liquid cooling solutions via standardized mounting patterns.
- Baseboard PWM fan headers and closed-loop fan curve control managed by the Bridge Controller.
- Independent thermal monitoring for NPU, memory banks, VRMs, and Bridge Controller.
- Automatic thermal throttling and fault reporting exposed to the host driver.
- User-serviceable cooling components designed for sustained inference workloads.

## 11. Physical Enclosure

- Conventional, off-the-shelf ATX or E-ATX desktop tower, workstation, or rackmount PC enclosures.
- Independent of host computer internal dimensions and slot limitations.
- Standard ATX motherboard standoffs, PSU bay, and airflow paths.
- Accessible processor, memory, power supply, and cooling components.
- Zero proprietary enclosure requirements.

## 12. Universal Protocol & Software Ecosystem

- Open, vendor-neutral **Universal Neural Compute Protocol (UNCP)** defined by [uncp-v1.0.md](uncp-v1.0.md) as a session-and-slot shared-memory protocol (no SQ/CQ rings, doorbells, or NVMe-derived descriptors), carrying portable tensor/graph execution commands over region-registered DMA.
- Single universal, open-source host OS driver (targeting Linux `drivers/accel` under PCIe Class `0x12`, Windows WDF, and a portable user-space `libuncp` library).
- Stable, generation-independent computational runtime ABI; hardware differences are absorbed by baseboard translation profiles in the Bridge Controller.
- Integration with established local inference frameworks, including `llama.cpp` / GGML, ONNX Runtime, and portable IRs (TOSA / StableHLO).
- Host-side workload scheduling, buffer allocation, and telemetry/diagnostics.
- Completely offline operation without manufacturer authentication or cloud services.

## 13. Open Ecosystem & Upgrade Strategy

The platform is designed as an open standard where independent vendors can supply compatible NPUs, baseboards, memory, cases, PSUs, and coolers, while the ecosystem creator can produce and monetize initial reference baseboards and Bridge Controllers.

The platform shall support independent replacement or upgrading of:

- Neural processing unit (NPU / compute module).
- Memory modules.
- Peripheral baseboard.
- Power supply.
- Cooling system.
- Host-link cables and host PCIe adapter.
- Physical PC enclosure.

Processor generations shall maintain interface compatibility wherever electrical, thermal, and communication requirements permit. Changes to memory technology may require new baseboard and processor-interface generations, but shall not require replacement of the case, power supply, cooling, or host software ecosystem.

## 14. Intended Workloads

- Large language model inference (especially sparse MoE and long-context models).
- Embedding generation and retrieval-augmented generation (RAG).
- Local agentic AI systems.
- Multimodal model inference.
- Speech recognition and synthesis.
- Image generation.
- Batch inference and document processing.
- Lightweight model fine-tuning where supported by the installed NPU.

## 15. Non-Goals

- Standalone networked appliance mode or an embedded general-purpose OS on the peripheral.
- Hybrid multi-host simultaneous arbitration.
- Conventional graphics rendering, gaming acceleration, or dedicated display output.
- Direct binary compatibility with proprietary GPU architectures (e.g., CUDA).
- Competition with enterprise HBM training clusters on absolute computational throughput.
- Mandatory dependence on proprietary memory technologies, enclosures, power supplies, or coolers.

## 16. Product Positioning

The Modular Neural Compute Platform occupies the space between monolithic consumer GPUs, soldered unified-memory mini-PCs, and enterprise server accelerators.

Its primary value proposition is an **open, commodity-PC-based peripheral ecosystem**: plug-and-play universal host software, user-expandable memory, and replaceable neural compute inside standard PC hardware.

**Standard PC hardware. Universal protocol. Expand the memory. Upgrade the processor. Keep everything else.**
