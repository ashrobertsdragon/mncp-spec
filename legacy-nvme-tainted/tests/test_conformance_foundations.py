"""Unit and mutation tests for Q1 independent conformance foundations (Q1.1-Q1.4)."""

from __future__ import annotations

import numpy as np

from conformance.abi_spec import (
    STRUCT_SPECS,
    validate_graph_hdr_reserved,
    validate_kv_seq_reserved,
    validate_op_cap_desc_reserved,
    validate_rope_scale_params_reserved,
    validate_seq_exec_desc_reserved,
    validate_sgl_reserved,
    validate_sqe_reserved,
    verify_c11_abi_with_gcc,
)
from conformance.golden_fixtures import build_all_golden_fixtures
from conformance.harness import (
    run_bounds_and_isolation_conformance,
    run_circular_queue_conformance,
    run_completion_ordering_conformance,
    run_descriptor_fuzz_conformance,
    run_numerical_gemm_conformance,
    run_resource_leak_conformance,
)
from conformance.mutation_suite import SpecCompliantTestTarget, run_mutation_campaign
from conformance.numerical_oracles import (
    SUBOP_ADD,
    SUBOP_DIV,
    SUBOP_MUL,
    SUBOP_SCALE,
    check_conformance_tolerance,
    oracle_elemwise,
    oracle_gemm,
    oracle_gemv,
    oracle_quant_cast,
)


def test_q1_1_golden_binary_abi_and_c11_gcc_match() -> None:
    """Verify all 15 golden binary fixtures, reserved-bit validators, and C11 gcc ABI offsets."""
    fixtures = build_all_golden_fixtures()
    assert len(fixtures) == len(STRUCT_SPECS)

    for name, fx in fixtures.items():
        layout = STRUCT_SPECS[name]
        assert len(fx.raw_bytes) == layout.size
        assert fx.expected_offsets == layout.field_offsets()
        unpacked = layout.packer.unpack(fx.raw_bytes)
        repacked = layout.packer.pack(*unpacked)
        assert repacked == fx.raw_bytes

    assert validate_sqe_reserved(fixtures["uncp_sqe"].raw_bytes)
    assert not validate_sqe_reserved(fixtures["uncp_sqe"].negative_reserved_bytes or b"")
    assert validate_sgl_reserved(fixtures["uncp_sgl_desc"].raw_bytes)
    assert not validate_sgl_reserved(fixtures["uncp_sgl_desc"].negative_reserved_bytes or b"")
    assert validate_graph_hdr_reserved(fixtures["uncp_graph_hdr"].raw_bytes)
    assert not validate_graph_hdr_reserved(fixtures["uncp_graph_hdr"].negative_reserved_bytes or b"")
    assert validate_kv_seq_reserved(fixtures["uncp_kv_seq_desc"].raw_bytes)
    assert not validate_kv_seq_reserved(fixtures["uncp_kv_seq_desc"].negative_reserved_bytes or b"")
    assert validate_op_cap_desc_reserved(fixtures["uncp_op_cap_desc"].raw_bytes)
    assert not validate_op_cap_desc_reserved(fixtures["uncp_op_cap_desc"].negative_reserved_bytes or b"")
    assert validate_seq_exec_desc_reserved(fixtures["uncp_seq_exec_desc"].raw_bytes)
    assert not validate_seq_exec_desc_reserved(fixtures["uncp_seq_exec_desc"].negative_reserved_bytes or b"")
    assert validate_rope_scale_params_reserved(fixtures["uncp_rope_scale_params"].raw_bytes)
    assert not validate_rope_scale_params_reserved(fixtures["uncp_rope_scale_params"].negative_reserved_bytes or b"")

    abi = verify_c11_abi_with_gcc()
    assert len(abi["sizes"]) == len(STRUCT_SPECS)
    assert abi["offsets_checked"] > 100


def test_q1_2_independent_fp64_numerical_oracles() -> None:
    """Verify independent FP64 GEMM, GEMV, broadcasting ELEMWISE, QUANT_CAST, and tolerances."""
    a = np.array([[1.0, -2.0, 3.0], [0.5, 4.0, -1.5]], dtype=np.float32)
    b = np.array([[2.0, 1.0, -1.0], [-0.5, 0.25, 2.0]], dtype=np.float32)
    bias = np.array([0.5, -1.0], dtype=np.float32)
    y_gemm = oracle_gemm(a, b, bias=bias, alpha=2.0, trans_a=False, trans_b=True, out_dtype="fp32")
    expected = (2.0 * (a.astype(np.float64) @ b.astype(np.float64).T) + bias).astype(np.float32)
    assert check_conformance_tolerance(y_gemm, expected, "reduction", "fp32", k_dim=3)["passed"]

    y_gemv = oracle_gemv(a[:1], b, bias=bias, alpha=1.0, trans_b=True, out_dtype="fp32")
    assert y_gemv.shape == (1, 2)

    bc_a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    bc_b = np.array([[10.0, 20.0, 30.0]], dtype=np.float32)
    assert np.allclose(oracle_elemwise(bc_a, bc_b, SUBOP_ADD), bc_a + bc_b)
    assert np.allclose(oracle_elemwise(bc_a, bc_b, SUBOP_MUL), bc_a * bc_b)
    assert np.allclose(oracle_elemwise(bc_a, None, SUBOP_SCALE, scalar=0.5), bc_a * 0.5)

    int_a = np.array([10, -7, 5], dtype=np.int32)
    int_b = np.array([2, 0, -2], dtype=np.int32)
    assert np.array_equal(
        oracle_elemwise(int_a, int_b, SUBOP_DIV, out_dtype="int32", is_integer=True),
        np.array([5, 0, -2], dtype=np.int32),
    )

    q_in = np.array([-300.0, -1.6, 0.0, 1.5, 2.5, 300.0], dtype=np.float32)
    q_i8 = oracle_quant_cast(q_in, "fp32", "int8", scale=1.0, saturate=True)
    assert np.array_equal(q_i8, np.array([-128, -2, 0, 2, 2, 127], dtype=np.int8))
    q_e5m2 = oracle_quant_cast(np.array([100000.0, -1.0], dtype=np.float32), "fp32", "fp8_e5m2", saturate=True)
    assert check_conformance_tolerance(q_e5m2, np.array([57344.0, -1.0], dtype=np.float32), "elementwise", "fp8_e5m2")["passed"]


def test_q1_3_protocol_harness_and_descriptor_fuzzing() -> None:
    """Verify queue wraparound, bounds/isolation, ordering, GEMM, 250-case fuzzer, and zero leaks."""
    dut = SpecCompliantTestTarget()
    run_circular_queue_conformance(dut, depths=(2, 5, 13, 64))
    run_bounds_and_isolation_conformance(dut)
    run_completion_ordering_conformance(dut)
    run_numerical_gemm_conformance(dut)
    run_descriptor_fuzz_conformance(dut, seed=42, iterations=250)
    run_resource_leak_conformance(dut, cycles=50)


def test_q1_4_mutation_campaign_kills_all_ten_defects() -> None:
    """Verify independent conformance suite kills 10/10 representative defect mutants."""
    results = run_mutation_campaign()
    assert len(results) == 10
    for mutant_name, killed in results.items():
        assert killed, f"Mutation escaped conformance suite: {mutant_name}"
