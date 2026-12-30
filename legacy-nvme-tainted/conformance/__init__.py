"""Independent specification-derived UNCP v0.2 conformance package (Q1.1-Q1.4)."""

from .abi_spec import STRUCT_SPECS, verify_c11_abi_with_gcc
from .golden_fixtures import build_all_golden_fixtures
from .harness import (
    UncpDeviceUnderTest,
    run_bounds_and_isolation_conformance,
    run_circular_queue_conformance,
    run_completion_ordering_conformance,
    run_descriptor_fuzz_conformance,
    run_numerical_gemm_conformance,
    run_resource_leak_conformance,
)
from .mutation_suite import SpecCompliantTestTarget, run_mutation_campaign
from .numerical_oracles import (
    check_conformance_tolerance,
    oracle_elemwise,
    oracle_gemm,
    oracle_gemv,
    oracle_quant_cast,
)

__all__ = [
    "STRUCT_SPECS",
    "SpecCompliantTestTarget",
    "UncpDeviceUnderTest",
    "build_all_golden_fixtures",
    "check_conformance_tolerance",
    "oracle_elemwise",
    "oracle_gemm",
    "oracle_gemv",
    "oracle_quant_cast",
    "run_bounds_and_isolation_conformance",
    "run_circular_queue_conformance",
    "run_completion_ordering_conformance",
    "run_descriptor_fuzz_conformance",
    "run_mutation_campaign",
    "run_numerical_gemm_conformance",
    "run_resource_leak_conformance",
    "verify_c11_abi_with_gcc",
]
