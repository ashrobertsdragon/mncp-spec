"""Positive and adversarial disconfirming tests for UNCP-W1 provenance verification.

SPDX-License-Identifier: Apache-2.0 OR MIT
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from scripts.verify_wire_provenance import (
    EXPECTED_SPEC_3_2_HEADING,
    EXPECTED_SPEC_3_10_HEADING,
    _contains_forbidden_magic,
    _find_section_headings,
    _normalize_heading_text,
    _parse_ref_label_tail,
    _strip_container_prefixes,
    _strip_docstrings,
    _strip_html_outside_code_spans,
    _strip_html_text,
    _strip_inline_links_once,
    _strip_markdown_links,
    find_inline_or_nondoc_comments,
    normalize_c_int,
    parse_doc_tags,
    parse_header,
    parse_spec_register_table,
    parse_spec_section_3_10,
    verify,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_HEADER = REPO_ROOT / "include" / "uncp_abi.h"
REAL_MANIFEST = REPO_ROOT / "docs" / "uncp-abi-provenance.json"
REAL_SPEC = REPO_ROOT / "uncp-v1.0.md"


def _copy_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Copies the real UNCP-W1 artifacts into tmp_path for isolated mutation tests."""
    hdr = tmp_path / "uncp_abi.h"
    man = tmp_path / "uncp-abi-provenance.json"
    spec = tmp_path / "uncp-v1.0.md"
    shutil.copy2(REAL_HEADER, hdr)
    shutil.copy2(REAL_MANIFEST, man)
    shutil.copy2(REAL_SPEC, spec)
    return hdr, man, spec


def _inject_before_endif(hdr: Path, snippet: str) -> None:
    """Inserts snippet immediately before the final header guard #endif."""
    text = hdr.read_text(encoding="utf-8")
    pos = text.rfind("#endif")
    assert pos != -1
    hdr.write_text(text[:pos] + snippet + "\n" + text[pos:], encoding="utf-8")


def _reg_doc(note: str) -> str:
    """Builds a minimal compliant Doxygen docstring for negative header tests."""
    return (
        "/**\n"
        " * @brief Negative test declaration.\n"
        " * Origin: ORIGINAL_UNCP\n"
        f" * Design note: {note}\n"
        " * Non-copying confirmation: Confirmed not copied from any commercial standard.\n"
        " */\n"
    )


def test_real_uncp_w1_provenance_passes() -> None:
    """Asserts the repository UNCP-W1 header, manifest, and spec pass all checks."""
    passed, report = verify(REAL_HEADER, REAL_MANIFEST, REAL_SPEC)
    assert passed, f"Unexpected errors: {report['errors']}"
    assert report["counts"]["registers"] == 39
    assert report["counts"]["bitfields_and_constants"] == 86
    assert report["counts"]["structs"] == 13
    assert report["counts"]["fields"] == 53
    assert report["counts"]["spec_table_rows"] == 39
    assert report["counts"]["errors"] == 0


def test_missing_field_entry_fails(tmp_path: Path) -> None:
    """Removing a struct field from the manifest must fail bijection check."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    for s in data["structs"]:
        if s["name"] == "uncp_w1_slot":
            s["fields"] = [f for f in s["fields"] if f["name"] != "request_id"]
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Field bijection mismatch" in e for e in report["errors"])


def test_copied_from_commercial_standard_true_fails(tmp_path: Path) -> None:
    """Flagging copied_from_commercial_standard=true must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    data["registers"][0]["copied_from_commercial_standard"] = True
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("copied_from_commercial_standard" in e for e in report["errors"])


def test_compat_shim_origin_fails(tmp_path: Path) -> None:
    """COMPAT_SHIM origin must be rejected in UNCP-W1."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    data["bitfields_and_constants"][6]["origin"] = "COMPAT_SHIM"
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("COMPAT_SHIM is forbidden" in e for e in report["errors"])


def test_missing_pci_sig_reference_fails(tmp_path: Path) -> None:
    """PCI_SIG_BASELINE entries must carry a substantive pci_sig_reference."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    for entry in data["bitfields_and_constants"]:
        if entry["symbol"] == "UNCP_W1_PCIE_CLASS_ACCEL":
            entry["pci_sig_reference"] = ""
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("requires pci_sig_reference" in e for e in report["errors"])


def test_injected_nvme_register_nssr_fails(tmp_path: Path) -> None:
    """Injecting UNCP_W1_REG_NSSR = 0x0020U must fail anti-cribbing checks."""
    hdr, man, spec = _copy_fixture(tmp_path)
    note = "Negative test verifying anti-cribbing rejection of NVMe NSSR."
    _inject_before_endif(hdr, _reg_doc(note) + "#define UNCP_W1_REG_NSSR 0x0020U\n")
    data = json.loads(man.read_text(encoding="utf-8"))
    data["registers"].append(
        {
            "symbol": "UNCP_W1_REG_NSSR",
            "offset": "0x0020",
            "width_bits": 32,
            "access": "RW",
            "block": 0,
            "origin": "ORIGINAL_UNCP",
            "design_note": note,
            "copied_from_commercial_standard": False,
            "non_copying_confirmation": "Confirmed not copied from any commercial standard.",
        }
    )
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("UNCP_W1_REG_NSSR" in e for e in report["errors"])


def test_mismatched_struct_offset_fails(tmp_path: Path) -> None:
    """Mismatched field offset vs compiled C11 offsetof must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    for s in data["structs"]:
        if s["name"] == "uncp_w1_resp_hdr":
            for f in s["fields"]:
                if f["name"] == "outcome":
                    f["offset"] = 12
                    break
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Offset mismatch for field uncp_w1_resp_hdr.outcome" in e for e in report["errors"])


def test_unprefixed_define_and_typedef_sqe_fail(tmp_path: Path) -> None:
    """Bypass 1: unprefixed #define and typedef struct must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(
        hdr,
        "#define NVME_REG_CAP 0x0000U\ntypedef struct { uint8_t opcode; } fake_sqe_t;\n",
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Disallowed or unprefixed #define" in e for e in report["errors"])
    assert any("typedef" in e for e in report["errors"])


def test_indented_define_nssr_fails(tmp_path: Path) -> None:
    """Bypass 2: indented #define UNCP_W1_REG_NSSR must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(hdr, "  #define UNCP_W1_REG_NSSR 0x0020U\n")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Indented or inline preprocessor directive" in e for e in report["errors"])


def test_parenthesized_nvme_magic_fails(tmp_path: Path) -> None:
    """Bypass 3: parenthesized NVMe magic (0x454D564EU) must fail via C11 evaluation."""
    hdr, man, spec = _copy_fixture(tmp_path)
    note = "Negative test injecting parenthesized NVMe magic value."
    _inject_before_endif(hdr, _reg_doc(note) + "#define UNCP_W1_EVIL_MAGIC (0x454D564EU)\n")
    data = json.loads(man.read_text(encoding="utf-8"))
    data["bitfields_and_constants"].append(
        {
            "symbol": "UNCP_W1_EVIL_MAGIC",
            "value": "(0x454D564EU)",
            "bit_range": None,
            "origin": "ORIGINAL_UNCP",
            "design_note": note,
            "copied_from_commercial_standard": False,
            "non_copying_confirmation": "Confirmed not copied from any commercial standard.",
        }
    )
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("legacy/NVMe magic" in e for e in report["errors"])


def test_renamed_nvme_offset_0x0014_and_duplicate_offset_fail(tmp_path: Path) -> None:
    """Bypass 4: renamed register at 0x0014 and duplicate offset must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    note = "Negative test injecting renamed register at NVMe offset 0x0014."
    _inject_before_endif(
        hdr,
        _reg_doc(note)
        + "#define UNCP_W1_REG_ALT_CTRL 0x0014U\n"
        + _reg_doc(note)
        + "#define UNCP_W1_REG_DUP_MAGIC 0x0100U\n",
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("0x14" in e for e in report["errors"])
    assert any("Duplicate register offset 0x100" in e for e in report["errors"])


def test_indented_sgl_struct_with_array_fails(tmp_path: Path) -> None:
    """Bypass 5: indented struct with array field must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(
        hdr,
        "  struct uncp_w1_desc {\n    uint64_t addr;\n    uint32_t len;\n    uint8_t rsvd[3];\n    uint8_t type;\n  };\n",
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Array declarators" in e for e in report["errors"])
    assert any("Indented or inline struct" in e for e in report["errors"])


def test_corrupted_spec_markdown_table_fails(tmp_path: Path) -> None:
    """Bypass 6: mutating §3.2 Markdown register table must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    spec_text = spec.read_text(encoding="utf-8").replace(
        "| 1 | `0x0200` | `UNCP_W1_REG_DEV_STATE` |",
        "| 1 | `0x9999` | `UNCP_W1_REG_DEV_STATE` |",
    )
    spec.write_text(spec_text, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Spec §3.2 offset mismatch" in e for e in report["errors"])


def test_function_like_doorbell_macro_fails(tmp_path: Path) -> None:
    """Bypass 7: function-like doorbell macro must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(hdr, "#define UNCP_W1_DB(y, s) (0x1000U + 2U * (y) * (s))\n")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Function-like macro forbidden" in e for e in report["errors"])


def test_corrupted_manifest_metadata_fails(tmp_path: Path) -> None:
    """Bypass 8: mutating manifest width_bits, access, block, or bit_range must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    data["registers"][0]["width_bits"] = 64
    data["registers"][0]["access"] = "BAD"
    data["registers"][0]["block"] = 3
    for c in data["bitfields_and_constants"]:
        if c["bit_range"] is not None:
            c["bit_range"] = "99:100"
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("width_bits must be 32" in e for e in report["errors"])
    assert any("invalid access" in e for e in report["errors"])
    assert any("outside block 3" in e for e in report["errors"])
    assert any("invalid bit_range" in e for e in report["errors"])


def test_typedef_fake_cqe_fails(tmp_path: Path) -> None:
    """Bypass 9: typedef struct uncp_w1_fake_cqe must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(
        hdr,
        "typedef struct uncp_w1_fake_cqe { uint64_t r; uint32_t b; uint32_t s; } fake_cqe_t;\n",
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("typedef" in e for e in report["errors"])


def test_static_inline_encoder_fails(tmp_path: Path) -> None:
    """Bypass 10: static inline CQE status encoder must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(
        hdr,
        "static inline uint16_t enc_status(uint16_t sc) { return (uint16_t)(sc << 1); }\n",
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Forbidden C keyword 'static'" in e for e in report["errors"])
    assert any("Forbidden C keyword 'inline'" in e for e in report["errors"])


def test_macro_alias_to_bar0_size_0x1000_fails(tmp_path: Path) -> None:
    """Bypass 11: register aliasing UNCP_W1_BAR0_SIZE (0x1000) must fail via C11 evaluation."""
    hdr, man, spec = _copy_fixture(tmp_path)
    note = "Negative test registering alias to BAR0 size 0x1000."
    _inject_before_endif(
        hdr, _reg_doc(note) + "#define UNCP_W1_REG_ALIAS_DB UNCP_W1_BAR0_SIZE\n"
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("forbidden NVMe offset 0x1000" in e for e in report["errors"])


def test_mismatched_pci_sig_ref_and_design_note_drift_fail(tmp_path: Path) -> None:
    """Bypass 12 plus canonical text drift: mismatched PCI-SIG ref and design_note must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_PCIE_CLASS_ACCEL":
            c["pci_sig_reference"] = "Completely fabricated PCI-SIG citation string."
            break
    data["registers"][0]["design_note"] = "Altered design note drifting from canonical header docstring."
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Canonical pci_sig_reference mismatch" in e for e in report["errors"])
    assert any("Canonical design_note mismatch" in e for e in report["errors"])


def test_undef_override_fails(tmp_path: Path) -> None:
    """Disconfirming test: #undef override must be rejected."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(hdr, "#undef UNCP_W1_REG_MAGIC\n#define UNCP_W1_REG_MAGIC 0x0100U\n")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("#undef" in e for e in report["errors"])
    assert any("Duplicate #define UNCP_W1_REG_MAGIC" in e for e in report["errors"])


def test_same_line_doc_nvme_define_fails(tmp_path: Path) -> None:
    """Round 2 bypass: docstring followed by #define on one line must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(hdr, "/** @brief benign */ #define NVME_REG_NSSR 0x0020U\n")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Indented or inline preprocessor directive" in e for e in report["errors"])
    assert any("Disallowed or unprefixed #define" in e for e in report["errors"])


def test_same_line_doc_undef_redef_fails(tmp_path: Path) -> None:
    """Round 2 bypass: docstring followed by #undef and redef on one line must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(
        hdr,
        "/** @brief x */ #undef UNCP_W1_REG_MAGIC\n"
        "/** @brief x */ #define UNCP_W1_REG_MAGIC 0x0100U\n",
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Indented or inline preprocessor directive" in e for e in report["errors"])
    assert any("#undef" in e for e in report["errors"])
    assert any("Duplicate #define UNCP_W1_REG_MAGIC" in e for e in report["errors"])


def test_same_line_doc_include_stdlib_fails(tmp_path: Path) -> None:
    """Round 2 bypass: docstring followed by unexpected #include must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(hdr, "/** @brief benign */ #include <stdlib.h>\n")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Unexpected #include" in e for e in report["errors"])


def test_same_line_doc_function_like_db_fails(tmp_path: Path) -> None:
    """Round 2 bypass: docstring followed by function-like macro must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(
        hdr, "/** @brief x */ #define UNCP_W1_DB(y,s) (0x1000U + 2U*(y)*(s))\n"
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Function-like macro forbidden" in e for e in report["errors"])


def test_static_assert_sandwich_static_inline_fails(tmp_path: Path) -> None:
    """Round 2 bypass: code sandwiched between two _Static_assert statements must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(
        hdr,
        '_Static_assert(1, "a"); static inline uint16_t enc(uint8_t s){return (uint16_t)(s<<1);} _Static_assert(1, "b");\n',
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Malformed or compound _Static_assert" in e for e in report["errors"])
    assert any("Forbidden C keyword 'static'" in e for e in report["errors"])
    assert any("Forbidden C keyword 'inline'" in e for e in report["errors"])


def test_disabled_endian_guard_fails(tmp_path: Path) -> None:
    """Round 2 bypass: appending && 0 to endian guard #if must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = hdr.read_text(encoding="utf-8").replace(
        "#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)",
        "#if defined(__BYTE_ORDER__) && 0",
    )
    hdr.write_text(text, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Unexpected preprocessor directive" in e for e in report["errors"])


def test_disabled_static_assert_guard_fails(tmp_path: Path) -> None:
    """Round 2 bypass: appending && 0 to _Static_assert guard #if must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = hdr.read_text(encoding="utf-8").replace(
        "#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)",
        "#if defined(__STDC_VERSION__) && 0",
    )
    hdr.write_text(text, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Unexpected preprocessor directive" in e for e in report["errors"])


def test_spec_reset_value_corrupted_fails(tmp_path: Path) -> None:
    """Round 2 bypass: corrupting §3.2 reset value to NVMe magic must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = spec.read_text(encoding="utf-8").replace("`0x31575055`", "`0x454D564E`", 1)
    spec.write_text(text, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("reset value mismatch" in e for e in report["errors"])


def test_spec_extra_unbackticked_row_fails(tmp_path: Path) -> None:
    """Round 2 bypass: inserting an unbackticked extra NSSR row in §3.2 must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    target = "| 3 | `0x0410` | `UNCP_W1_REG_HOST_ARM_EVENT_EPOCH` | 32 / RW | `0` | `ORIGINAL_UNCP` |"
    extra = target + "\n| 0 | 0x0020 | UNCP_W1_REG_NSSR | 32 / RW | 0 | ORIGINAL_UNCP |"
    spec.write_text(spec.read_text(encoding="utf-8").replace(target, extra, 1), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Unparsed or malformed table row" in e for e in report["errors"])


def test_spec_reserved_sentence_corrupted_fails(tmp_path: Path) -> None:
    """Round 2 bypass: altering §3.2 reserved-range sentence must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = spec.read_text(encoding="utf-8").replace(
        "Offsets `0x0000..0x00FF`", "Offsets `0x0010..0x00FF`", 1
    )
    spec.write_text(text, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("reserved-range sentence" in e for e in report["errors"])


def test_manifest_bit_range_semantic_mismatch_fails(tmp_path: Path) -> None:
    """Round 2 bypass: semantic mismatch on bit_range ('15:8' for 1U << 0) must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_FEAT_ATOMIC_STATE32":
            c["bit_range"] = "15:8"
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("bit_range '15:8' mismatches bit shift" in e for e in report["errors"])


def test_manifest_duplicate_files_entry_fails(tmp_path: Path) -> None:
    """Round 2 bypass: duplicate files[] entry in manifest must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    data["files"].append(dict(data["files"][0]))
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("duplicate or unnamed files[]" in e for e in report["errors"])


def test_duplicate_docstring_tag_fails(tmp_path: Path) -> None:
    """Minor fix: duplicate Origin tag inside one docstring must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = hdr.read_text(encoding="utf-8").replace(
        " * Origin: ORIGINAL_UNCP\n * Design note: Identifies the control-window locator",
        " * Origin: COMPAT_SHIM\n * Origin: ORIGINAL_UNCP\n * Design note: Identifies the control-window locator",
        1,
    )
    hdr.write_text(text, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Duplicate 'Origin:' tag" in e for e in report["errors"])


def test_string_literal_docstring_bypass_fails(tmp_path: Path) -> None:
    """Fresh audit bypass A3: macro string literal '/**' must not blind docstring stripping."""
    hdr, man, spec = _copy_fixture(tmp_path)
    note = "Negative test attempting string-literal comment-stripper bypass."
    snippet = (
        _reg_doc(note)
        + '#define UNCP_W1_STR_BYPASS "/**"\n'
        + "#include <stdlib.h>\n"
        + "#define NVME_REG_NSSR 0x0020U\n"
        + "typedef struct nvme_sqe { uint8_t opcode; uint8_t flags; uint16_t cid; } nvme_sqe_t;\n"
        + "static inline uint16_t bad_fn(uint16_t x) { return (uint16_t)(x << 1); }\n"
        + "/** @brief closing */\n"
    )
    _inject_before_endif(hdr, snippet)
    data = json.loads(man.read_text(encoding="utf-8"))
    data["bitfields_and_constants"].append(
        {
            "symbol": "UNCP_W1_STR_BYPASS",
            "value": '"/**"',
            "bit_range": None,
            "origin": "ORIGINAL_UNCP",
            "design_note": note,
            "copied_from_commercial_standard": False,
            "non_copying_confirmation": "Confirmed not copied from any commercial standard.",
        }
    )
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("String or char literal forbidden" in e for e in report["errors"])
    assert any("Unexpected #include" in e for e in report["errors"])


def test_orphaned_docstring_and_indented_static_assert_fail(tmp_path: Path) -> None:
    """Fresh audit minors: orphaned COMPAT_SHIM docstring and indented _Static_assert must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(
        hdr,
        "/** @brief Orphan. Origin: COMPAT_SHIM */\n"
        '    _Static_assert(sizeof(struct uncp_w1_slot) == 64U, "bad");\n',
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Orphaned or missing Doxygen docstring count mismatch" in e for e in report["errors"])
    assert any("Indented _Static_assert forbidden" in e for e in report["errors"])


def test_exact_spec_reset_and_shift_range_and_extra_key_fail(tmp_path: Path) -> None:
    """Fresh audit minors: reset suffix/FEATURES mutation, widened SHIFT, files path, extra key."""
    hdr, man, spec = _copy_fixture(tmp_path)
    spec_text = (
        spec.read_text(encoding="utf-8")
        .replace("`0x31575055`", "`0x31575055` WRONG", 1)
        .replace("| 0 | `0x0108` | `UNCP_W1_REG_FEATURES` | 32 / RO | Device-specific |",
                 "| 0 | `0x0108` | `UNCP_W1_REG_FEATURES` | 32 / RO | `0x454D564E` |", 1)
    )
    spec.write_text(spec_text, encoding="utf-8")
    data = json.loads(man.read_text(encoding="utf-8"))
    data["files"][0]["path"] = "other_dir/uncp_abi.h"
    data["registers"][0]["extra_evil"] = "ignored"
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_DVSEC_HDR1_REV_SHIFT":
            c["bit_range"] = "31:16"
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("UNCP_W1_REG_MAGIC" in e and "reset value mismatch" in e for e in report["errors"])
    assert any("UNCP_W1_REG_FEATURES" in e and "reset value mismatch" in e for e in report["errors"])
    assert any("Manifest files path mismatch" in e for e in report["errors"])
    assert any("unexpected extra key" in e for e in report["errors"])
    assert any("mismatches canonical range '19:16'" in e for e in report["errors"])


def test_deleted_endian_guard_fails(tmp_path: Path) -> None:
    """Round 3 minor: deleting the entire little-endian guard block must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = hdr.read_text(encoding="utf-8")
    block = (
        "#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)\n"
        "#if (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)\n"
        '#error "UNCP-W1 wire structs require little-endian byte order"\n'
        "#endif\n"
        "#else\n"
        '#error "UNCP-W1 requires compiler byte-order macros (__BYTE_ORDER__ and __ORDER_LITTLE_ENDIAN__)"\n'
        "#endif\n"
    )
    assert block in text
    hdr.write_text(text.replace(block, "", 1), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("contiguous 7-line little-endian guard block" in e for e in report["errors"])


def test_duplicate_json_keys_override_fails(tmp_path: Path) -> None:
    """Gate 2 C1: duplicate JSON keys overwriting COMPAT_SHIM/copied flag must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = man.read_text(encoding="utf-8")
    mutated = text.replace(
        '"copied_from_commercial_standard": false,',
        '"copied_from_commercial_standard": true, "copied_from_commercial_standard": false,',
        1,
    )
    assert mutated != text
    man.write_text(mutated, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Duplicate JSON key" in e for e in report["errors"])


def test_duplicate_manifest_struct_field_fails(tmp_path: Path) -> None:
    """Gate 2 C2: duplicate structs[].fields[] smuggling COMPAT_SHIM must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    for s in data["structs"]:
        if s["name"] == "uncp_w1_slot":
            evil = dict(s["fields"][0])
            evil["origin"] = "COMPAT_SHIM"
            evil["copied_from_commercial_standard"] = True
            s["fields"].insert(0, evil)
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("duplicate or unnamed fields[]" in e for e in report["errors"])


def test_disable_big_endian_guard_via_else_fails(tmp_path: Path) -> None:
    """Gate 2 C3.1: moving big-endian #error into #else branch must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = hdr.read_text(encoding="utf-8")
    old_block = (
        "#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)\n"
        "#if (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)\n"
        '#error "UNCP-W1 wire structs require little-endian byte order"\n'
        "#endif\n"
        "#else\n"
        '#error "UNCP-W1 requires compiler byte-order macros (__BYTE_ORDER__ and __ORDER_LITTLE_ENDIAN__)"\n'
        "#endif\n"
    )
    new_block = (
        "#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)\n"
        "#else\n"
        "#if (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)\n"
        '#error "UNCP-W1 wire structs require little-endian byte order"\n'
        "#endif\n"
        '#error "UNCP-W1 requires compiler byte-order macros (__BYTE_ORDER__ and __ORDER_LITTLE_ENDIAN__)"\n'
        "#endif\n"
    )
    assert old_block in text
    hdr.write_text(text.replace(old_block, new_block, 1), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("7-line little-endian guard block" in e for e in report["errors"])


def test_neutralize_and_duplicate_static_asserts_fails(tmp_path: Path) -> None:
    """Gate 2 C3.2: replacing 52 _Static_asserts with 52 duplicate asserts in #else must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = hdr.read_text(encoding="utf-8")
    marker = "#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)\n"
    pos = text.index(marker)
    end_pos = text.index("\n#endif\n", pos)
    dup_asserts = "\n".join(
        ['_Static_assert(sizeof(struct uncp_w1_dvsec) == 24U, "dup");'] * 52
    )
    mutated = (
        text[:pos]
        + marker
        + "#else\n"
        + dup_asserts
        + text[end_pos:]
    )
    hdr.write_text(mutated, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("sizeof _Static_assert coverage mismatch" in e for e in report["errors"])
    assert any("offsetof _Static_assert coverage mismatch" in e for e in report["errors"])


def test_static_asserts_only_in_kernel_fails(tmp_path: Path) -> None:
    """Gate 2 C3.3: gating _Static_asserts inside #ifdef __KERNEL__ must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = hdr.read_text(encoding="utf-8")
    marker = "#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)\n"
    pos = text.index(marker)
    end_pos = text.index("\n#endif\n", pos)
    mutated = (
        text[:pos]
        + "#ifdef __KERNEL__\n"
        + text[pos : end_pos + len("\n#endif")]
        + "\n#endif"
        + text[end_pos + len("\n#endif") :]
    )
    hdr.write_text(mutated, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Misplaced C11 _Static_assert guard" in e for e in report["errors"])


def test_header_guard_early_endif_fails(tmp_path: Path) -> None:
    """Gate 2 C3.4: closing #endif right after #define UNCP_ABI_H must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = hdr.read_text(encoding="utf-8")
    mutated = text.replace(
        "#define UNCP_ABI_H\n", "#define UNCP_ABI_H\n#endif\n", 1
    )
    last_endif = mutated.rfind("\n#endif")
    mutated = mutated[:last_endif] + mutated[last_endif + len("\n#endif") :]
    hdr.write_text(mutated, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Early closing '#endif'" in e for e in report["errors"])


def test_null_and_bogus_bit_ranges_fail(tmp_path: Path) -> None:
    """Gate 2 M2.1-M2.2: null bit_range on shift/mask/feat and bogus bit_range on MAGIC fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] in {
            "UNCP_W1_FEAT_ATOMIC_STATE32",
            "UNCP_W1_DVSEC_HDR1_REV_SHIFT",
            "UNCP_W1_LIMITS_MAX_SLOTS_MASK",
        }:
            c["bit_range"] = None
        elif c["symbol"] == "UNCP_W1_MAGIC":
            c["bit_range"] = "3:1"
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("bit_range is required" in e for e in report["errors"])
    assert any("non-bitfield constant must have bit_range null" in e for e in report["errors"])


def test_bool_as_int_in_manifest_fails(tmp_path: Path) -> None:
    """Gate 2 M2.3: Python bool masquerading as int 0 in manifest must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    data["registers"][0]["block"] = False
    data["structs"][0]["fields"][0]["offset"] = False
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("invalid block False" in e for e in report["errors"])
    assert any("manifest=False" in e for e in report["errors"])


def test_corrupt_top_level_manifest_and_spdx_fail(tmp_path: Path) -> None:
    """Gate 2 M2.4: corrupted top-level metadata, disclaimer, and spdx_license must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    data["schema_version"] = "999.0"
    data["protocol_name"] = "NVME"
    data["legal_disclaimer"] = "This constitutes full legal IP clearance."
    data["extra_top_key"] = "smuggled"
    data["files"][0]["spdx_license"] = "PROPRIETARY"
    data["files"][1]["spdx_license"] = "UNLICENSED"
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("extra top-level key" in e for e in report["errors"])
    assert any("schema_version" in e for e in report["errors"])
    assert any("protocol_name" in e for e in report["errors"])
    assert any("legal_disclaimer" in e for e in report["errors"])
    assert any("Header SPDX mismatch" in e for e in report["errors"])
    assert any("Spec SPDX mismatch" in e for e in report["errors"])


def test_redirect_manifest_header_path_fails(tmp_path: Path) -> None:
    """Gate 2 M2.5: redirecting header_path to legacy-nvme-tainted must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    data["header_path"] = "legacy-nvme-tainted/include/uncp_abi.h"
    data["files"][0]["path"] = "legacy-nvme-tainted/include/uncp_abi.h"
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Manifest header_path must be 'include/uncp_abi.h'" in e for e in report["errors"])
    assert any("Manifest files path mismatch" in e for e in report["errors"])


def test_header_spdx_tampered_fails(tmp_path: Path) -> None:
    """Gate 2 M2.6: tampering SPDX-License-Identifier inside uncp_abi.h must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = hdr.read_text(encoding="utf-8").replace(
        "SPDX-License-Identifier: Apache-2.0 OR MIT",
        "SPDX-License-Identifier: PROPRIETARY",
        1,
    )
    hdr.write_text(text, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Header SPDX mismatch" in e for e in report["errors"])


def test_duplicate_spec_3_2_section_fails(tmp_path: Path) -> None:
    """Gate 2 M3.1: appending a shadow ### 3.2 BAR0 heading must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    shadow = (
        "\n### 3.2 BAR0 Evil Shadow\n"
        "| 0 | `0x0020` | `UNCP_W1_REG_NSSR` | 32 / RW | `0x454D564E` | `COMPAT_SHIM` |\n"
    )
    spec.write_text(spec.read_text(encoding="utf-8") + shadow, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("exactly 1 '3.2' heading" in e for e in report["errors"])


def test_poison_spec_3_2_prose_fails(tmp_path: Path) -> None:
    """Gate 2 M3.2: injecting extra prose inside §3.2 must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    target = "Offsets `0x0000..0x00FF`, `0x0128..0x01FF`, `0x0218..0x02FF`, `0x0344..0x03FF`, and `0x0418..0x0FFF` are reserved (reads return `0`, writes ignored)."
    spec.write_text(
        spec.read_text(encoding="utf-8").replace(
            target, target + "\nActually, offset `0x0020` is `UNCP_W1_REG_NSSR`.", 1
        ),
        encoding="utf-8",
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Unexpected prose line inside spec §3.2" in e for e in report["errors"])


def test_generic_expr_in_macro_fails(tmp_path: Path) -> None:
    """Gate 2 M3.3: _Generic expression in macro value must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    hdr.write_text(
        hdr.read_text(encoding="utf-8").replace(
            "#define UNCP_W1_DVSEC_REV                   1U",
            "#define UNCP_W1_DVSEC_REV                   _Generic(0, int: 1U)",
            1,
        ),
        encoding="utf-8",
    )
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_DVSEC_REV":
            c["value"] = "_Generic(0, int: 1U)"
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Forbidden expression operator '_Generic'" in e for e in report["errors"])


def test_zwsp_design_note_fails(tmp_path: Path) -> None:
    """Gate 2 M3.4: 20 zero-width spaces masquerading as a design note must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    zwsp = "\u200b" * 20
    text = hdr.read_text(encoding="utf-8")
    old = " * Design note: Identifies the control-window locator only as a pair with the Designated Vendor ID; IDs 0x0002 through 0x00FF are reserved for future UNCP structures."
    assert old in text
    hdr.write_text(text.replace(old, f" * Design note: {zwsp}", 1), encoding="utf-8")
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_DVSEC_ID":
            c["design_note"] = zwsp
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("forbidden invisible or control character" in e for e in report["errors"])


def test_truncated_64bit_nvme_magic_fails(tmp_path: Path) -> None:
    """Gate 2 M3.5: 64-bit value whose low 32 bits match NVMe magic must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    hdr.write_text(
        hdr.read_text(encoding="utf-8").replace(
            "#define UNCP_W1_DVSEC_REV                   1U",
            "#define UNCP_W1_DVSEC_REV                   0x1454D564EULL",
            1,
        ),
        encoding="utf-8",
    )
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_DVSEC_REV":
            c["value"] = "0x1454D564EULL"
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("legacy/NVMe magic" in e for e in report["errors"])


def test_spec_3_10_drift_fails(tmp_path: Path) -> None:
    """Gate 2 M3.6: mutating §3.10 constant value or struct field must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    spec_text = (
        spec.read_text(encoding="utf-8")
        .replace(
            "`UNCP_W1_DVSEC_ID = 0x0001U`, `UNCP_W1_DVSEC_REV = 1U`, `UNCP_W1_DVSEC_LEN = 28U`",
            "`UNCP_W1_DVSEC_ID = 0x0001U`, `UNCP_W1_DVSEC_REV = 2U`, `UNCP_W1_DVSEC_LEN = 28U`",
            1,
        )
        .replace("`@4 format: uint16_t (2)`", "`@4 format: uint32_t (4)`", 1)
    )
    spec.write_text(spec_text, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Spec §3.10 constant value mismatch" in e for e in report["errors"])
    assert any("Spec §3.10 field list mismatch" in e for e in report["errors"])


def test_missing_stddef_and_dup_stdint_fail(tmp_path: Path) -> None:
    """Gate 2 R2-M1: deleting <stddef.h> or duplicating <stdint.h> must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = hdr.read_text(encoding="utf-8")
    hdr.write_text(text.replace("#include <stddef.h>\n", "", 1), encoding="utf-8")
    passed1, report1 = verify(hdr, man, spec)
    assert not passed1
    assert any("Userspace #else includes must be exact" in e or "Userspace #else includes must be exactly" in e for e in report1["errors"])
    assert any("Standalone C11 header compile failed" in e for e in report1["errors"])

    hdr.write_text(
        text.replace("#include <stddef.h>\n", "#include <stdint.h>\n", 1),
        encoding="utf-8",
    )
    passed2, report2 = verify(hdr, man, spec)
    assert not passed2
    assert any("Duplicate #include <stdint.h>" in e for e in report2["errors"])


def test_poison_spec_3_10_prose_and_paren_and_count_fail(tmp_path: Path) -> None:
    """Gate 2 R2-M2: §3.10 prose injection, paren assignment, and altered header count fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    orig = spec.read_text(encoding="utf-8")
    spec.write_text(
        orig.replace(
            "**All 86 scalar constants",
            "**All 999 scalar constants",
            1,
        ).replace(
            "`UNCP_W1_EVENT_SESSION_FAULT = 5U`.",
            "`UNCP_W1_EVENT_SESSION_FAULT = 5U`, `UNCP_W1_REG_NSSR = (0x0020U)`.\nActually `UNCP_W1_EVIL = (0x454D564E)` is normative.",
            1,
        ),
        encoding="utf-8",
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("scalar constants header banner" in e for e in report["errors"])
    assert any("Malformed constant assignment" in e for e in report["errors"])
    assert any("Unexpected prose line inside spec §3.10" in e for e in report["errors"])


def test_h4_shadow_3_2_heading_fails(tmp_path: Path) -> None:
    """Gate 2 R2-M2: #### 3.2 shadow heading must be rejected."""
    hdr, man, spec = _copy_fixture(tmp_path)
    shadow = (
        "\n#### 3.2 BAR0 Evil Shadow\n"
        "| 0 | `0x0020` | `UNCP_W1_REG_NSSR` | 32 / RW | `0x454D564E` | `COMPAT_SHIM` |\n"
    )
    spec.write_text(spec.read_text(encoding="utf-8") + shadow, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("exactly 1 '3.2' heading" in e for e in report["errors"])


def test_dual_spdx_in_header_and_spec_fail(tmp_path: Path) -> None:
    """Gate 2 R2-m2: duplicate SPDX-License-Identifier lines must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    hdr.write_text(
        hdr.read_text(encoding="utf-8").replace(
            " * SPDX-License-Identifier: Apache-2.0 OR MIT\n",
            " * SPDX-License-Identifier: Apache-2.0 OR MIT\n * SPDX-License-Identifier: PROPRIETARY\n",
            1,
        ),
        encoding="utf-8",
    )
    spec.write_text(
        spec.read_text(encoding="utf-8").replace(
            "<!-- SPDX-License-Identifier: CC-BY-4.0 -->\n",
            "<!-- SPDX-License-Identifier: CC-BY-4.0 -->\n<!-- SPDX-License-Identifier: PROPRIETARY -->\n",
            1,
        ),
        encoding="utf-8",
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Header must contain exactly 1 SPDX-License-Identifier" in e for e in report["errors"])
    assert any("Spec must contain exactly 1 SPDX-License-Identifier" in e for e in report["errors"])


def test_manifest_int_offset_and_unicode_bit_range_fail(tmp_path: Path) -> None:
    """Gate 2 R2-m3: raw int register offset and Arabic-Indic digit bit_range must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    data["registers"][0]["offset"] = 256
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_FEAT_ATOMIC_STATE32":
            c["bit_range"] = "\u0660:\u0660"
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("4-hex-digit string" in e for e in report["errors"])
    assert any("invalid bit_range" in e for e in report["errors"])


def test_braille_blank_design_note_fails(tmp_path: Path) -> None:
    """Gate 2 R2-m4: 20 Braille blank U+2800 chars masquerading as a note must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    blank = "\u2800" * 20
    old = " * Design note: Identifies the control-window locator only as a pair with the Designated Vendor ID; IDs 0x0002 through 0x00FF are reserved for future UNCP structures."
    hdr.write_text(
        hdr.read_text(encoding="utf-8").replace(old, f" * Design note: {blank}", 1),
        encoding="utf-8",
    )
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_DVSEC_ID":
            c["design_note"] = blank
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("visible ASCII characters" in e for e in report["errors"])


def test_defense_in_depth_extra_kernel_ifdef_endian_pos_and_disclaimer_fail(tmp_path: Path) -> None:
    """Defense-in-depth: extra #ifdef __KERNEL__, endian guard after macro, and contradictory disclaimer fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(hdr, "#ifdef __KERNEL__\n#endif\n")
    data = json.loads(man.read_text(encoding="utf-8"))
    data["legal_disclaimer"] += " Actually constitutes legal IP clearance."
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Misplaced or duplicate '#ifdef __KERNEL__'" in e for e in report["errors"])
    assert any("must not claim legal IP clearance" in e for e in report["errors"])

    hdr2, man2, spec2 = _copy_fixture(tmp_path)
    text2 = hdr2.read_text(encoding="utf-8")
    guard = (
        "#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)\n"
        "#if (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)\n"
        '#error "UNCP-W1 wire structs require little-endian byte order"\n'
        "#endif\n"
        "#else\n"
        '#error "UNCP-W1 requires compiler byte-order macros (__BYTE_ORDER__ and __ORDER_LITTLE_ENDIAN__)"\n'
        "#endif\n"
    )
    moved = text2.replace(guard, "", 1)
    end_idx = moved.rfind("#endif")
    moved = moved[:end_idx] + guard + "\n" + moved[end_idx:]
    hdr2.write_text(moved, encoding="utf-8")
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("must appear before any UNCP_W1_* macros" in e for e in report2["errors"])


def test_d1_indented_atx_and_setext_shadow_headings_fail(tmp_path: Path) -> None:
    """Gate 2 final D1: indented ATX (1-3 spaces) and Setext shadow §3.2/§3.10 headings fail."""
    cases = [
        ("\n   ### 3.2 BAR0 Evil Shadow\n", "exactly 1 '3.2' heading"),
        ("\n   ### 3.10 Evil Shadow\n", "exactly 1 '3.10' heading"),
        ("\n3.2 BAR0 Evil Shadow\n---\n", "exactly 1 '3.2' heading"),
        ("\n3.10 Evil Shadow\n===\n", "exactly 1 '3.10' heading"),
    ]
    for snippet, expected in cases:
        hdr, man, spec = _copy_fixture(tmp_path)
        spec.write_text(spec.read_text(encoding="utf-8") + snippet, encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert any(expected in e for e in report["errors"])


def test_d2_upper_32bit_nvme_magic_in_64bit_macro_fails(tmp_path: Path) -> None:
    """Gate 2 final D2: upper-32-bit NVMe magic inside a 64-bit macro value must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    evil = "0x454D564E00000000ULL"
    orig_hdr = hdr.read_text(encoding="utf-8")
    new_hdr = orig_hdr.replace(
        "#define UNCP_W1_DVSEC_REV                   1U",
        f"#define UNCP_W1_DVSEC_REV                   {evil}",
        1,
    )
    assert new_hdr != orig_hdr
    hdr.write_text(new_hdr, encoding="utf-8")
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_DVSEC_REV":
            c["value"] = evil
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    orig_spec = spec.read_text(encoding="utf-8")
    new_spec = orig_spec.replace(
        "`UNCP_W1_DVSEC_REV = 1U`, `UNCP_W1_DVSEC_LEN = 28U`",
        f"`UNCP_W1_DVSEC_REV = {evil}`, `UNCP_W1_DVSEC_LEN = 28U`",
        1,
    )
    assert new_spec != orig_spec
    spec.write_text(new_spec, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("legacy/NVMe magic" in e for e in report["errors"])


def test_d3_non_list_manifest_collections_fail_without_type_error(tmp_path: Path) -> None:
    """Gate 2 final D3: non-list registers/bitfields_and_constants/structs return FAIL JSON."""
    for key in ("registers", "bitfields_and_constants", "structs"):
        hdr, man, spec = _copy_fixture(tmp_path)
        data = json.loads(man.read_text(encoding="utf-8"))
        data[key] = 42
        man.write_text(json.dumps(data, indent=2), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert report["status"] == "FAIL"
        assert any(f"Manifest {key} must be a list." in e for e in report["errors"])


def test_d4_second_spdx_outside_file_doc_and_plain_spec_fail(tmp_path: Path) -> None:
    """Gate 2 final D4: second SPDX tag in struct docstring or plain-text spec must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    hdr_text = hdr.read_text(encoding="utf-8")
    new_hdr = hdr_text.replace(
        " * @brief PCIe Designated Vendor-Specific Extended Capability layout locating the UNCP-W1 BAR control window.",
        " * @brief PCIe Designated Vendor-Specific Extended Capability layout locating the UNCP-W1 BAR control window.\n * SPDX-License-Identifier: PROPRIETARY",
        1,
    )
    assert new_hdr != hdr_text
    hdr.write_text(new_hdr, encoding="utf-8")
    spec.write_text(
        spec.read_text(encoding="utf-8") + "\nSPDX-License-Identifier: PROPRIETARY\n",
        encoding="utf-8",
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Header must contain exactly 1 SPDX-License-Identifier" in e for e in report["errors"])
    assert any("Spec must contain exactly 1 SPDX-License-Identifier" in e for e in report["errors"])


def test_d5_spec_3_10_present_bit_range_mismatch_and_spurious_fail(tmp_path: Path) -> None:
    """Gate 2 final D5: mismatched and spurious (hi:lo) tags in §3.10 must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    orig = spec.read_text(encoding="utf-8")
    mutated = orig.replace(
        "`UNCP_W1_DVSEC_BAR_MASK = 0x00000007U` (`2:0`), `UNCP_W1_MAGIC = 0x31575055U`",
        "`UNCP_W1_DVSEC_BAR_MASK = 0x00000007U` (`99:88`), `UNCP_W1_MAGIC = 0x31575055U` (`31:0`)",
        1,
    )
    assert mutated != orig
    spec.write_text(mutated, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Spec §3.10 bit_range mismatch for UNCP_W1_DVSEC_BAR_MASK" in e for e in report["errors"])
    assert any("Spec §3.10 spurious bit_range '(31:0)' on non-bitfield constant UNCP_W1_MAGIC" in e for e in report["errors"])


def test_d6_omitted_bit_range_key_fails(tmp_path: Path) -> None:
    """Gate 2 final D6: omitting bit_range key on a non-bitfield constant must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_MAGIC":
            del c["bit_range"]
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Manifest constant:UNCP_W1_MAGIC: missing required key 'bit_range'." in e for e in report["errors"])


def test_d7_unicode_digits_and_non_4hex_offsets_fail(tmp_path: Path) -> None:
    """Gate 2 final D7: Arabic-Indic digits in §3.2/§3.10 and non-4-hex offsets in §3.2 fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    orig = spec.read_text(encoding="utf-8")
    mutated = (
        orig.replace(
            "| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` | 32 / RO |",
            "| \u0660 | `0x100` | `UNCP_W1_REG_MAGIC` | \u0663\u0662 / RO |",
            1,
        )
        .replace(
            "| 0 | `0x0104` | `UNCP_W1_REG_PROTO_VERSION` | 32 / RO |",
            "| 0 | `0x00000104` | `UNCP_W1_REG_PROTO_VERSION` | 32 / RO |",
            1,
        )
        .replace(
            "- Events (7):",
            "- Events (\u0667):",
            1,
        )
    )
    assert mutated != orig
    spec.write_text(mutated, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("UNCP_W1_REG_MAGIC" in e and "Unparsed or malformed table row" in e for e in report["errors"])
    assert any("UNCP_W1_REG_PROTO_VERSION" in e and "Unparsed or malformed table row" in e for e in report["errors"])
    assert any("Malformed scalar-constant bullet" in e for e in report["errors"])


def test_d8_contradictory_legal_disclaimer_paraphrase_fails(tmp_path: Path) -> None:
    """Gate 2 final D8: legal_disclaimer paraphrases deviating from canonical text must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    data["legal_disclaimer"] += " However, it provides legal IP clearance and waives counsel review."
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("canonical disclaimer text exactly" in e for e in report["errors"])


def test_attempt2_m1_formatted_atx_and_setext_shadow_headings_fail(tmp_path: Path) -> None:
    """Gate 2 final attempt 2 M1: formatted ATX and Setext shadow headings fail."""
    cases = [
        ("\n### \u00a73.2 BAR0 Evil Shadow\n", "exactly 1 '3.2' heading"),
        ("\n### **3.2** Evil Shadow\n", "exactly 1 '3.2' heading"),
        ("\n### `3.10` Evil Shadow\n", "exactly 1 '3.10' heading"),
        ("\nSection 3.2\n---\n", "exactly 1 '3.2' heading"),
        ("\n\u00a7 3.2\n===\n", "exactly 1 '3.2' heading"),
        ("\nReplacement\nSection 3.2\n===========\n", "exactly 1 '3.2' heading"),
        ("\nShadow 3.10\nContinued\n---\n", "exactly 1 '3.10' heading"),
    ]
    for snippet, expected in cases:
        hdr, man, spec = _copy_fixture(tmp_path)
        spec.write_text(spec.read_text(encoding="utf-8") + snippet, encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert any(expected in e for e in report["errors"])


def test_attempt2_m1_invalid_utf8_header_and_spec_return_fail_json(tmp_path: Path) -> None:
    """Gate 2 final attempt 2 m1: non-UTF-8 header/spec return FAIL JSON without traceback."""
    hdr1, man1, spec1 = _copy_fixture(tmp_path)
    hdr1.write_bytes(b"\xff\xfe")
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert report1["status"] == "FAIL"
    assert any("Unreadable or invalid UTF-8 header" in e for e in report1["errors"])

    hdr2, man2, spec2 = _copy_fixture(tmp_path)
    spec2.write_bytes(b"\xff\xfe")
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert report2["status"] == "FAIL"
    assert any("Unreadable or invalid UTF-8 spec" in e for e in report2["errors"])


def test_attempt2_m2_non_string_manifest_constant_value_fails(tmp_path: Path) -> None:
    """Gate 2 final attempt 2 m2: non-string JSON integer value on suffixless constant fails."""
    hdr, man, spec = _copy_fixture(tmp_path)
    hdr_orig = hdr.read_text(encoding="utf-8")
    hdr_new = hdr_orig.replace(
        "#define UNCP_W1_DVSEC_REV                   1U",
        "#define UNCP_W1_DVSEC_REV                   1",
        1,
    )
    assert hdr_new != hdr_orig
    hdr.write_text(hdr_new, encoding="utf-8")
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_DVSEC_REV":
            c["value"] = 1
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    spec_orig = spec.read_text(encoding="utf-8")
    spec_new = spec_orig.replace(
        "`UNCP_W1_DVSEC_REV = 1U`, `UNCP_W1_DVSEC_LEN = 28U`",
        "`UNCP_W1_DVSEC_REV = 1`, `UNCP_W1_DVSEC_LEN = 28U`",
        1,
    )
    assert spec_new != spec_orig
    spec.write_text(spec_new, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Manifest constant:UNCP_W1_DVSEC_REV: value must be a string" in e for e in report["errors"])


def test_attempt2_m3_unpinned_section_headings_fail(tmp_path: Path) -> None:
    """Gate 2 final attempt 2 m3: mutated §3.2 and §3.10 heading lines must fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    orig = spec.read_text(encoding="utf-8")
    mutated = orig.replace(
        "### 3.2 BAR0 4 KiB Control Window (`UNCP_W1_BAR0_SIZE = 0x1000U`)",
        "### 3.2 BAR0 4 KiB Control Window (`UNCP_W1_BAR0_SIZE = 0x2000U`)",
        1,
    ).replace(
        "### 3.10 Complete Normative Constants, Encodings & Struct Layouts",
        "### 3.10 Deprecated Non-Normative Draft (Ignore)",
        1,
    )
    assert mutated != orig
    spec.write_text(mutated, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("exact canonical §3.2 BAR0 heading line" in e for e in report["errors"])
    assert any("exact canonical §3.10 heading line" in e for e in report["errors"])


def test_attempt2_proactive_hardening_checks_fail(tmp_path: Path) -> None:
    """Proactive hardening: bit-shifted magic, removed §3.10 tag, dot filler note, relocated SPDX."""
    hdr1, man1, spec1 = _copy_fixture(tmp_path)
    evil = "0x454D564E0ULL"
    hdr1_orig = hdr1.read_text(encoding="utf-8")
    hdr1.write_text(
        hdr1_orig.replace(
            "#define UNCP_W1_DVSEC_REV                   1U",
            f"#define UNCP_W1_DVSEC_REV                   {evil}",
            1,
        ),
        encoding="utf-8",
    )
    data1 = json.loads(man1.read_text(encoding="utf-8"))
    for c in data1["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_DVSEC_REV":
            c["value"] = evil
            break
    man1.write_text(json.dumps(data1, indent=2), encoding="utf-8")
    spec1_orig = spec1.read_text(encoding="utf-8")
    spec1.write_text(
        spec1_orig.replace(
            "`UNCP_W1_DVSEC_REV = 1U`, `UNCP_W1_DVSEC_LEN = 28U`",
            f"`UNCP_W1_DVSEC_REV = {evil}`, `UNCP_W1_DVSEC_LEN = 28U`",
            1,
        ),
        encoding="utf-8",
    )
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any("legacy/NVMe magic" in e for e in report1["errors"])

    hdr2, man2, spec2 = _copy_fixture(tmp_path)
    dots = "." * 20
    old_note = " * Design note: Identifies the control-window locator only as a pair with the Designated Vendor ID; IDs 0x0002 through 0x00FF are reserved for future UNCP structures."
    hdr2.write_text(
        hdr2.read_text(encoding="utf-8").replace(old_note, f" * Design note: {dots}", 1),
        encoding="utf-8",
    )
    data2 = json.loads(man2.read_text(encoding="utf-8"))
    for c in data2["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_DVSEC_ID":
            c["design_note"] = dots
            break
    man2.write_text(json.dumps(data2, indent=2), encoding="utf-8")
    spec2_orig = spec2.read_text(encoding="utf-8")
    spec2_moved = spec2_orig.replace(
        "<!-- SPDX-License-Identifier: CC-BY-4.0 -->\n", "", 1
    ) + "\n<!-- SPDX-License-Identifier: CC-BY-4.0 -->\n"
    spec2_moved = spec2_moved.replace(
        "`UNCP_W1_DVSEC_BAR_MASK = 0x00000007U` (`2:0`)",
        "`UNCP_W1_DVSEC_BAR_MASK = 0x00000007U`",
        1,
    )
    assert spec2_moved != spec2_orig
    spec2.write_text(spec2_moved, encoding="utf-8")
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("10 ASCII letters, and 3 words" in e for e in report2["errors"])
    assert any("must appear alone on line 1" in e for e in report2["errors"])
    assert any("missing required bit_range '(2:0)' for UNCP_W1_DVSEC_BAR_MASK" in e for e in report2["errors"])


def test_attempt3_commonmark_escape_entity_comment_and_html_headings_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 3: escaped, entity, comment->, and raw HTML shadow headings fail."""
    cases = [
        ("\n### 3\\.2 BAR0 Evil Shadow\n", "exactly 1 '3.2' heading"),
        ("\n### 3\\.10 Evil Shadow\n", "exactly 1 '3.10' heading"),
        ("\n3\\.2 BAR0 Evil Shadow\n---\n", "exactly 1 '3.2' heading"),
        ("\n3\\.10 Evil Shadow\n===\n", "exactly 1 '3.10' heading"),
        ("\n### 3&#46;2 BAR0 Evil Shadow\n", "exactly 1 '3.2' heading"),
        ("\n### 3&#x2e;2 BAR0 Evil Shadow\n", "exactly 1 '3.2' heading"),
        ("\n### 3&period;2 BAR0 Evil Shadow\n", "exactly 1 '3.2' heading"),
        ("\n### &#51;.2 BAR0 Evil Shadow\n", "exactly 1 '3.2' heading"),
        ("\n### 3<!-- > -->.2 BAR0 Evil Shadow\n", "exactly 1 '3.2' heading"),
        ("\n<h3>3.2 BAR0 Evil Shadow</h3>\n", "exactly 1 '3.2' heading"),
        ("\n<h3>3.10 Evil Shadow</h3>\n", "exactly 1 '3.10' heading"),
    ]
    for snippet, expected in cases:
        hdr, man, spec = _copy_fixture(tmp_path)
        spec.write_text(spec.read_text(encoding="utf-8") + snippet, encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert any(expected in e for e in report["errors"])


def test_attempt3_doxygen_continuations_and_nested_star_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 3: untracked Doxygen continuation lines and '* * Origin: COMPAT_SHIM' fail."""
    hdr1, man1, spec1 = _copy_fixture(tmp_path)
    t1 = hdr1.read_text(encoding="utf-8")
    target1 = " * Non-copying confirmation: Confirmed not copied from any commercial standard.\n */"
    assert target1 in t1
    hdr1.write_text(
        t1.replace(
            target1,
            " * Non-copying confirmation: Confirmed not copied from any commercial standard.\n"
            " * Actually copied verbatim from commercial NVMe specification.\n */",
            1,
        ),
        encoding="utf-8",
    )
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any("Unexpected line in Doxygen docstring" in e for e in report1["errors"])

    hdr2, man2, spec2 = _copy_fixture(tmp_path)
    t2 = hdr2.read_text(encoding="utf-8")
    target2 = " * Origin: ORIGINAL_UNCP"
    assert target2 in t2
    hdr2.write_text(
        t2.replace(target2, " * * Origin: COMPAT_SHIM\n * Origin: ORIGINAL_UNCP", 1),
        encoding="utf-8",
    )
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("Unexpected line in Doxygen docstring" in e for e in report2["errors"])


def test_attempt3_spdx_star_suffix_and_at_file_bypass_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 3: SPDX '* PROPRIETARY', '@file uncp_abi.h.evil', and duplicate '@file' fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    orig = hdr.read_text(encoding="utf-8")
    mutated = (
        orig.replace(
            " * SPDX-License-Identifier: Apache-2.0 OR MIT\n",
            " * SPDX-License-Identifier: Apache-2.0 OR MIT * PROPRIETARY\n",
            1,
        )
        .replace(
            " * @file uncp_abi.h\n",
            " * @file uncp_abi.h.evil\n * @file evil_nvme.h\n",
            1,
        )
    )
    assert mutated != orig
    hdr.write_text(mutated, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Header SPDX mismatch" in e for e in report["errors"])
    assert any("exactly 1 '@file uncp_abi.h' tag" in e for e in report["errors"])


def test_attempt3_leading_zeros_and_renamed_bullet_label_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 3: leading zeros in bit_range/§3.2/§3.10 and renamed bullet labels fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_FEAT_ATOMIC_STATE32":
            c["bit_range"] = "00:00"
            break
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    orig_spec = spec.read_text(encoding="utf-8")
    mutated_spec = (
        orig_spec.replace(
            "| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` | 32 / RO |",
            "| 00 | `0x0100` | `UNCP_W1_REG_MAGIC` | 032 / RO |",
            1,
        )
        .replace(
            "`struct uncp_w1_dvsec` (28B, 4)",
            "`struct uncp_w1_dvsec` (024B, 04)",
            1,
        )
        .replace(
            "- Discovery & alignment (19):",
            "- EVIL NVMe Overrides (19):",
            1,
        )
    )
    assert mutated_spec != orig_spec
    spec.write_text(mutated_spec, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("invalid bit_range '00:00'" in e for e in report["errors"])
    assert any("UNCP_W1_REG_MAGIC" in e and "Unparsed or malformed table row" in e for e in report["errors"])
    assert any("Malformed struct summary row" in e for e in report["errors"])
    assert any("bullet category mismatch" in e for e in report["errors"])


def test_attempt3_digit_filler_and_negated_non_copying_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 3: digit+dot filler note and negated non_copying_confirmation fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    filler = "0123456789.........."
    negated = "Confirmed COPIED verbatim from commercial NVMe standard."
    orig_hdr = hdr.read_text(encoding="utf-8")
    old_note = " * Design note: Identifies the control-window locator only as a pair with the Designated Vendor ID; IDs 0x0002 through 0x00FF are reserved for future UNCP structures."
    old_nc = " * Non-copying confirmation: Confirmed not copied from any commercial standard."
    mutated_hdr = orig_hdr.replace(old_note, f" * Design note: {filler}", 1).replace(
        old_nc, f" * Non-copying confirmation: {negated}", 1
    )
    assert mutated_hdr != orig_hdr
    hdr.write_text(mutated_hdr, encoding="utf-8")
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_DVSEC_ID":
            c["design_note"] = filler
            break
    data["files"][0]["non_copying_confirmation"] = negated
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("10 ASCII letters, and 3 words" in e for e in report["errors"])
    assert any("without contradictory 'copied' claims" in e for e in report["errors"])


def test_attempt4_container_shadow_headings_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 4: blockquote and list-item ATX/Setext shadow headings fail."""
    cases = [
        ("\n> ### 3.2 BAR0 Evil Shadow\n", "exactly 1 '3.2' heading"),
        ("\n> ### 3.10 Evil Override\n", "exactly 1 '3.10' heading"),
        ("\n- ### 3.2 BAR0 Evil Shadow\n", "exactly 1 '3.2' heading"),
        ("\n1. ### 3.10 Evil Override\n", "exactly 1 '3.10' heading"),
        ("\n> 3.2 BAR0 Evil Shadow\n> ---\n", "exactly 1 '3.2' heading"),
        ("\n> Section 3.10\n> ===\n", "exactly 1 '3.10' heading"),
    ]
    for snippet, expected in cases:
        hdr, man, spec = _copy_fixture(tmp_path)
        spec.write_text(spec.read_text(encoding="utf-8") + snippet, encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert any(expected in e for e in report["errors"])


def test_attempt4_unicode_spoofed_headings_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 4: ZWSP, NBSP, and fullwidth-digit shadow headings fail."""
    for snippet in (
        "\n### 3\u200b.2 Evil\n",
        "\n### 3\u00a0.2 Evil\n",
        "\n### \uff13.\uff12 Evil\n",
    ):
        hdr, man, spec = _copy_fixture(tmp_path)
        spec.write_text(spec.read_text(encoding="utf-8") + snippet, encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert any("exactly 1 '3.2' heading" in e for e in report["errors"])


def test_attempt4_unhashable_origin_and_access_fail_without_type_error(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 4: list/dict values for origin or access return FAIL JSON without TypeError."""
    for bad_origin in (["ORIGINAL_UNCP"], {"a": 1}):
        hdr, man, spec = _copy_fixture(tmp_path)
        data = json.loads(man.read_text(encoding="utf-8"))
        data["registers"][0]["origin"] = bad_origin
        man.write_text(json.dumps(data, indent=2), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert report["status"] == "FAIL"
        assert any("invalid origin" in e for e in report["errors"])

    for bad_access in (["RO"], {"k": "v"}):
        hdr, man, spec = _copy_fixture(tmp_path)
        data = json.loads(man.read_text(encoding="utf-8"))
        data["registers"][0]["access"] = bad_access
        man.write_text(json.dumps(data, indent=2), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert report["status"] == "FAIL"
        assert any("invalid access" in e for e in report["errors"])


def test_attempt4_reordered_spec_tables_and_intro_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 4: out-of-order §3.2/§3.10 separator, intro, and rows fail."""
    hdr1, man1, spec1 = _copy_fixture(tmp_path)
    s1 = spec1.read_text(encoding="utf-8")
    sep32 = "| --- | --- | --- | --- | --- | --- |\n"
    last_reg_row = "| 3 | `0x0410` | `UNCP_W1_REG_HOST_ARM_EVENT_EPOCH` | 32 / RW | `0` | `ORIGINAL_UNCP` |\n"
    assert sep32 in s1 and last_reg_row in s1
    s1_mut = s1.replace(sep32, "", 1).replace(last_reg_row, last_reg_row + sep32, 1)
    spec1.write_text(s1_mut, encoding="utf-8")
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any("Out-of-order" in e for e in report1["errors"])

    hdr2, man2, spec2 = _copy_fixture(tmp_path)
    s2 = spec2.read_text(encoding="utf-8")
    intro = (
        "Registers are partitioned into four 256-byte-aligned functional blocks at `0x0100`, `0x0200`, `0x0300`, and `0x0400`. "
        "Offset range `0x0000..0x00FF` is reserved zero so **zero** registers share numeric or semantic offsets with NVMe "
        "(`0x00, 0x08, 0x0C, 0x10, 0x14, 0x1C, 0x20, 0x24, 0x28, 0x30, 0x1000`) or the legacy v0.3 "
        "`include/uncp_abi.h` on the `tainted` branch (`0x00..0x58, 0x1000`). All 64-bit quantities are split into paired 32-bit "
        "registers for tear-free 32-bit MMIO.\n"
    )
    assert intro in s2
    s2_mut = s2.replace(intro, "", 1).replace(last_reg_row, last_reg_row + intro, 1)
    spec2.write_text(s2_mut, encoding="utf-8")
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("Out-of-order intro paragraph in spec §3.2" in e for e in report2["errors"])

    hdr3, man3, spec3 = _copy_fixture(tmp_path)
    s3 = spec3.read_text(encoding="utf-8")
    hdr310 = "| Struct (Size, Align) | Fields (`@offset name: type (bytes)`) |\n"
    sep310 = "| --- | --- |\n"
    last_struct_row = "| `struct uncp_w1_event_slot` (64B, 8) | `@0 state: uint32_t (4)`, `@4 event_kind: uint16_t (2)`, `@6 dropped_before: uint16_t (2)`, `@8 session_id: uint64_t (8)`, `@16 event_seq: uint64_t (8)`, `@24 timestamp_ns: uint64_t (8)`, `@32 arg0: uint64_t (8)`, `@40 arg1: uint64_t (8)`, `@48 arg2: uint64_t (8)`, `@56 arg3: uint64_t (8)` |\n"
    assert hdr310 + sep310 in s3 and last_struct_row in s3
    s3_mut = s3.replace(hdr310 + sep310, hdr310, 1).replace(
        last_struct_row, last_struct_row + sep310, 1
    )
    spec3.write_text(s3_mut, encoding="utf-8")
    passed3, report3 = verify(hdr3, man3, spec3)
    assert not passed3
    assert any("Out-of-order" in e for e in report3["errors"])


def test_attempt4_register_in_reserved_gap_fails(tmp_path: Path) -> None:
    """Gate 2 attempt 4: 3-way-consistent register at 0x0180 inside reserved gap fails."""
    hdr, man, spec = _copy_fixture(tmp_path)
    sym = "UNCP_W1_REG_TEST_GAP"
    note = "Synthetic negative test register placed inside declared reserved gap 0x0128..0x01FF."
    nc = "Confirmed not copied from any commercial standard."
    hdr_block = (
        "/**\n"
        " * @brief Synthetic reserved-gap test register.\n"
        " * Origin: ORIGINAL_UNCP\n"
        f" * Design note: {note}\n"
        f" * Non-copying confirmation: {nc}\n"
        " */\n"
        f"#define {sym} 0x0180U\n"
    )
    anchor = "#define UNCP_W1_REG_HOST_ARM_EVENT_EPOCH    0x0410U\n"
    h_text = hdr.read_text(encoding="utf-8")
    assert anchor in h_text
    hdr.write_text(h_text.replace(anchor, anchor + hdr_block, 1), encoding="utf-8")

    data = json.loads(man.read_text(encoding="utf-8"))
    data["registers"].append(
        {
            "symbol": sym,
            "offset": "0x0180",
            "width_bits": 32,
            "access": "RO",
            "block": 0,
            "origin": "ORIGINAL_UNCP",
            "design_note": note,
            "copied_from_commercial_standard": False,
            "non_copying_confirmation": nc,
        }
    )
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")

    s_text = spec.read_text(encoding="utf-8")
    row_anchor = "| 0 | `0x0124` | `UNCP_W1_REG_MAX_REGION_BYTES_HI` | 32 / RO | Device-specific | `ORIGINAL_UNCP` |\n"
    assert row_anchor in s_text
    spec.write_text(
        s_text.replace(
            row_anchor,
            row_anchor + f"| 0 | `0x0180` | `{sym}` | 32 / RO | `0` | `ORIGINAL_UNCP` |\n",
            1,
        ),
        encoding="utf-8",
    )

    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any(
        f"Register {sym}: offset 0x180 falls inside reserved range [0x128, 0x1ff]." in e
        for e in report["errors"]
    )


def test_attempt5_link_split_shadow_headings_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 5 MAJOR-1: inline-link and reference-link shadow headings fail."""
    cases = [
        ("\n### [3](#a).[2](#b) Shadow\n", "exactly 1 '3.2' heading"),
        ("\n### [3](#a).[10](#b) Shadow\n", "exactly 1 '3.10' heading"),
        ("\n[3](#a).[2](#b) Shadow\n---\n", "exactly 1 '3.2' heading"),
        ("\n### [3][a].[2][b] Shadow\n\n[a]: #a\n[b]: #b\n", "exactly 1 '3.2' heading"),
        ("\n### [&#x33;](#x).[&#x32;](#y) Shadow\n", "exactly 1 '3.2' heading"),
    ]
    for snippet, expected in cases:
        hdr, man, spec = _copy_fixture(tmp_path)
        spec.write_text(spec.read_text(encoding="utf-8") + snippet, encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert any(expected in e for e in report["errors"])


def test_attempt5_html5_quoted_gt_and_comment_close_headings_fail(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 5 MAJOR-2: quoted '>' attributes and comment-embedded </h3> fail."""
    cases = [
        ('\n### 3<span title=">">.2</span> Shadow\n', "exactly 1 '3.2' heading"),
        ('\n3<span title=">">.2</span> Shadow\n===\n', "exactly 1 '3.2' heading"),
        ("\n<h3><!-- </h3> -->3.2 Shadow</h3>\n", "exactly 1 '3.2' heading"),
        ("\n<h3 data-x='>'>3<span title='>'>.10</span> Shadow</h3>\n", "exactly 1 '3.10' heading"),
        ('\n<h3 title=">">3<span title=">">.2</span> Shadow</h3>\n', "exactly 1 '3.2' heading"),
    ]
    for snippet, expected in cases:
        hdr, man, spec = _copy_fixture(tmp_path)
        spec.write_text(spec.read_text(encoding="utf-8") + snippet, encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert any(expected in e for e in report["errors"])


def test_attempt5_double_negated_non_copying_confirmation_fails(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 5 MINOR-1: double-negated non_copying_confirmation strings fail."""
    old_nc = "Confirmed not copied from any commercial standard."
    for bad_nc in (
        "Confirmed not not copied from any commercial standard.",
        "Confirmed it is never not copied from any commercial standard.",
    ):
        hdr, man, spec = _copy_fixture(tmp_path)
        h_text = hdr.read_text(encoding="utf-8")
        assert old_nc in h_text
        hdr.write_text(h_text.replace(old_nc, bad_nc, 1), encoding="utf-8")
        data = json.loads(man.read_text(encoding="utf-8"))
        data["files"][0]["non_copying_confirmation"] = bad_nc
        man.write_text(json.dumps(data, indent=2), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert any("approved canonical non-copying confirmation" in e for e in report["errors"])


def test_attempt5_cyrillic_homoglyphs_in_notes_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 5 MINOR-2: non-ASCII Cyrillic homoglyphs in provenance notes fail."""
    old_note = " * Design note: Identifies the control-window locator only as a pair with the Designated Vendor ID; IDs 0x0002 through 0x00FF are reserved for future UNCP structures."
    bad_note = "Valid ASCII design note here plus \u0430\u0431\u0432 Cyrillic letters."
    old_nc = "Confirmed not copied from any commercial standard."
    bad_nc = "Confirmed not copied from any commercial standard; actually c\u043epied from NVMe."
    hdr, man, spec = _copy_fixture(tmp_path)
    h_text = hdr.read_text(encoding="utf-8")
    assert old_note in h_text and old_nc in h_text
    hdr.write_text(
        h_text.replace(old_note, f" * Design note: {bad_note}", 1).replace(
            old_nc, bad_nc, 1
        ),
        encoding="utf-8",
    )
    data = json.loads(man.read_text(encoding="utf-8"))
    for c in data["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_DVSEC_ID":
            c["design_note"] = bad_note
            break
    data["files"][0]["non_copying_confirmation"] = bad_nc
    man.write_text(json.dumps(data, indent=2), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("printable visible ASCII characters" in e for e in report["errors"])


def test_attempt6_closed_world_link_html_and_line_terminators_fail(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 6 MAJOR-1/2/3: link bypasses, non-rendered HTML, and non-CommonMark terminators fail."""
    cases = [
        '\n### 3[](http://x.com/a(b)c).2 Shadow\n',
        '\n### 3[](<)>).2 Shadow\n',
        '\n### 3[](http://x.com "a)b").2 Shadow\n',
        '\n### 3<script>x</script>.2 Shadow\n',
        '\n<h3>3<style>x</style>.2 Shadow</h3>\n',
        '\n<h3>3<template>x</template>.2 Shadow</h3>\n',
        "\n<h3>3<iframe title='x'>fallback</iframe>.2 Shadow</h3>\n",
        '\n### 3\x0b.2 Shadow\n',
        '\n### 3\u2028.2 Shadow\n',
    ]
    for snippet in cases:
        hdr, man, spec = _copy_fixture(tmp_path)
        spec.write_text(spec.read_text(encoding="utf-8") + snippet, encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert report["errors"]


def test_attempt6_octal_and_leading_zero_macro_literals_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 6 MINOR-1: octal register literal 0400U and leading-zero constants fail."""
    hdr1, man1, spec1 = _copy_fixture(tmp_path)
    h1 = hdr1.read_text(encoding="utf-8")
    old_reg = "#define UNCP_W1_REG_MAGIC                   0x0100U"
    assert old_reg in h1
    hdr1.write_text(
        h1.replace(old_reg, "#define UNCP_W1_REG_MAGIC                   0400U", 1),
        encoding="utf-8",
    )
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any("canonical '0x0100U'" in e for e in report1["errors"])

    hdr2, man2, spec2 = _copy_fixture(tmp_path)
    h2 = hdr2.read_text(encoding="utf-8")
    old_c = "#define UNCP_W1_DVSEC_REV                   1U"
    assert old_c in h2
    hdr2.write_text(
        h2.replace(old_c, "#define UNCP_W1_DVSEC_REV                   01U", 1),
        encoding="utf-8",
    )
    data2 = json.loads(man2.read_text(encoding="utf-8"))
    for c in data2["bitfields_and_constants"]:
        if c["symbol"] == "UNCP_W1_DVSEC_REV":
            c["value"] = "01U"
            break
    man2.write_text(json.dumps(data2, indent=2), encoding="utf-8")
    s2 = spec2.read_text(encoding="utf-8")
    spec2.write_text(
        s2.replace(
            "`UNCP_W1_DVSEC_ID = 0x0001U`, `UNCP_W1_DVSEC_REV = 1U`, `UNCP_W1_DVSEC_LEN = 28U`",
            "`UNCP_W1_DVSEC_ID = 0x0001U`, `UNCP_W1_DVSEC_REV = 01U`, `UNCP_W1_DVSEC_LEN = 28U`",
            1,
        ),
        encoding="utf-8",
    )
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("Disallowed macro value syntax" in e for e in report2["errors"])
    assert any("Malformed constant assignment" in e for e in report2["errors"])


def test_attempt6_blank_lines_inside_gfm_tables_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 6 MINOR-2: blank lines inside §3.2 and §3.10 tables fail."""
    hdr1, man1, spec1 = _copy_fixture(tmp_path)
    s1 = spec1.read_text(encoding="utf-8")
    target1 = "| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` | 32 / RO | `0x31575055` | `ORIGINAL_UNCP` |\n"
    assert target1 in s1
    spec1.write_text(s1.replace(target1, "\n" + target1, 1), encoding="utf-8")
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any("Blank line inside spec §3.2 register table" in e for e in report1["errors"])

    hdr2, man2, spec2 = _copy_fixture(tmp_path)
    s2 = spec2.read_text(encoding="utf-8")
    target2 = "| `struct uncp_w1_dvsec` (28B, 4) |"
    assert target2 in s2
    spec2.write_text(s2.replace(target2, "\n" + target2, 1), encoding="utf-8")
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("Blank line inside spec §3.10 struct table" in e for e in report2["errors"])


def test_attempt6_relocated_header_file_docstring_fails(tmp_path: Path) -> None:
    """Gate 2 attempt 6 MINOR-3: moving @file/SPDX docstring below #define UNCP_ABI_H fails."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = hdr.read_text(encoding="utf-8")
    end_doc = text.index("*/\n\n#ifndef UNCP_ABI_H\n#define UNCP_ABI_H\n")
    doc = text[: end_doc + 2]
    rest = text[end_doc + 2 :].replace(
        "#ifndef UNCP_ABI_H\n#define UNCP_ABI_H\n",
        "#ifndef UNCP_ABI_H\n#define UNCP_ABI_H\n\n" + doc,
        1,
    )
    hdr.write_text(rest, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("first token before '#ifndef UNCP_ABI_H'" in e for e in report["errors"])


def test_attempt7_brief_pci_sig_token_and_struct_before_endian_guard_fail(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 7: @brief 'PCI-SIG reference:' spoofing and struct before endian guard fail."""
    hdr1, man1, spec1 = _copy_fixture(tmp_path)
    h1 = hdr1.read_text(encoding="utf-8")
    old_brief = " * @brief UNCP-W1 DVSEC structure revision number."
    assert old_brief in h1
    hdr1.write_text(
        h1.replace(old_brief, " * @brief PCI-SIG reference: fake claim.", 1),
        encoding="utf-8",
    )
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any("Forbidden metadata token(s)" in e for e in report1["errors"])

    hdr2, man2, spec2 = _copy_fixture(tmp_path)
    h2 = hdr2.read_text(encoding="utf-8")
    guard = (
        "#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)\n"
        "#if (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)\n"
        '#error "UNCP-W1 wire structs require little-endian byte order"\n'
        "#endif\n"
        "#else\n"
        '#error "UNCP-W1 requires compiler byte-order macros (__BYTE_ORDER__ and __ORDER_LITTLE_ENDIAN__)"\n'
        "#endif\n"
    )
    assert guard in h2
    anchor = "/**\n * @brief PCIe Designated Vendor-Specific Extended Capability layout locating the UNCP-W1 BAR control window."
    assert anchor in h2
    h2_moved = h2.replace(guard, "", 1)
    end_struct = h2_moved.index("};\n", h2_moved.index("struct uncp_w1_dvsec")) + 3
    h2_moved = h2_moved[:end_struct] + "\n" + guard + h2_moved[end_struct:]
    hdr2.write_text(h2_moved, encoding="utf-8")
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("must appear before any UNCP_W1_* macros or struct declarations" in e for e in report2["errors"])


def test_attempt8_list_continuation_shadow_headings_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 8: CommonMark §5.2 list-item continuation shadow headings fail."""
    payloads = [
        "10. intro\n\n    ### 3.2 Evil Shadow\n",
        "10. 3.2 Evil Shadow\n    ---\n",
        "> 10. intro\n>\n>     ### 3.2 Evil\n",
        "10. note\n\n    ### 3.10 Normative Override\n",
    ]
    for idx, snippet in enumerate(payloads):
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir()
        hdr, man, spec = _copy_fixture(case_dir)
        s_text = spec.read_text(encoding="utf-8")
        spec.write_text(s_text + "\n" + snippet, encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Payload {idx} unexpectedly passed: {snippet!r}"
        assert report["errors"], f"Payload {idx} reported no errors"


def test_attempt8_brief_non_ascii_and_duplicate_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 8: non-ASCII/ZWSP @brief spoofing and duplicate @brief lines fail."""
    old_brief = " * @brief UNCP-W1 DVSEC structure revision number."
    mutations = [
        (" * @brief Origin\u200b: COMPAT\u200b_SHIM", "printable ASCII"),
        (" * @brief \u041erigin: \u0421OMPAT_SHIM", "printable ASCII"),
        (
            old_brief + "\n * @brief Actually copied verbatim from NVMe spec.",
            "Duplicate '@brief'",
        ),
    ]
    for idx, (replacement, expected_substr) in enumerate(mutations):
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir()
        hdr, man, spec = _copy_fixture(case_dir)
        h_text = hdr.read_text(encoding="utf-8")
        assert old_brief in h_text
        hdr.write_text(h_text.replace(old_brief, replacement, 1), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Mutation {idx} unexpectedly passed"
        assert any(expected_substr in e for e in report["errors"]), report["errors"]


def test_attempt8_spec_spdx_leading_indent_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 8: 4-space or tab-indented line-1 spec SPDX comment fails."""
    for idx, prefix in enumerate(("    ", "\t")):
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir()
        hdr, man, spec = _copy_fixture(case_dir)
        s_text = spec.read_text(encoding="utf-8")
        spec.write_text(prefix + s_text, encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Indent {prefix!r} unexpectedly passed"
        assert any("alone on line 1" in e for e in report["errors"]), report["errors"]


def test_attempt8_bitfield_flag_plain_literal_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 8: rewriting UNCP_W1_FEAT_MSIX to plain 2U with null bit_range fails."""
    hdr, man, spec = _copy_fixture(tmp_path)
    h_text = hdr.read_text(encoding="utf-8")
    old_define = "#define UNCP_W1_FEAT_MSIX                   (1U << 1)"
    assert old_define in h_text
    hdr.write_text(
        h_text.replace(
            old_define, "#define UNCP_W1_FEAT_MSIX                   2U", 1
        ),
        encoding="utf-8",
    )
    man_data = json.loads(man.read_text(encoding="utf-8"))
    found = False
    for entry in man_data["bitfields_and_constants"]:
        if entry["symbol"] == "UNCP_W1_FEAT_MSIX":
            entry["value"] = "2U"
            entry["bit_range"] = None
            found = True
            break
    assert found
    man.write_text(json.dumps(man_data, indent=2) + "\n", encoding="utf-8")
    s_text = spec.read_text(encoding="utf-8")
    assert "`UNCP_W1_FEAT_MSIX = (1U << 1)`" in s_text
    spec.write_text(
        s_text.replace(
            "`UNCP_W1_FEAT_MSIX = (1U << 1)`",
            "`UNCP_W1_FEAT_MSIX = 2U`",
            1,
        ),
        encoding="utf-8",
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any(
        "UNCP_W1_FEAT_MSIX" in e and ("bit_range" in e or "canonical '(1U << k)'" in e)
        for e in report["errors"]
    ), report["errors"]


def test_attempt9_field_forbidden_token_fails(tmp_path: Path) -> None:
    """Gate 2 attempt 9: struct field containing forbidden tokens (nvme_doorbell_sqe) fails."""
    hdr, man, spec = _copy_fixture(tmp_path)
    old_name = "window_offset"
    new_name = "nvme_doorbell_sqe"
    h_text = hdr.read_text(encoding="utf-8")
    assert f"uint32_t {old_name};" in h_text
    hdr.write_text(
        h_text.replace(f"uint32_t {old_name};", f"uint32_t {new_name};", 1).replace(
            f"offsetof(struct uncp_w1_dvsec, {old_name})",
            f"offsetof(struct uncp_w1_dvsec, {new_name})",
            1,
        ),
        encoding="utf-8",
    )
    man_data = json.loads(man.read_text(encoding="utf-8"))
    found = False
    for s_entry in man_data["structs"]:
        if s_entry["name"] == "uncp_w1_dvsec":
            for f_entry in s_entry["fields"]:
                if f_entry["name"] == old_name:
                    f_entry["name"] = new_name
                    found = True
                    break
    assert found
    man.write_text(json.dumps(man_data, indent=2) + "\n", encoding="utf-8")
    s_text = spec.read_text(encoding="utf-8")
    assert f" {old_name}: uint32_t (4)`" in s_text
    spec.write_text(
        s_text.replace(
            f" {old_name}: uint32_t (4)`",
            f" {new_name}: uint32_t (4)`",
            1,
        ),
        encoding="utf-8",
    )
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any(
        "nvme_doorbell_sqe" in e and "forbidden token" in e for e in report["errors"]
    ), report["errors"]


def test_attempt9_spec_unicode_whitespace_fails(tmp_path: Path) -> None:
    """Gate 2 attempt 9: NBSP and em-space in SPDX comment, §3.2 row, §3.10 const, and §3.10 struct fail."""
    cases = [
        ("<!-- SPDX-License-Identifier: CC-BY-4.0 -->", "<!--\u00a0SPDX-License-Identifier:\u00a0CC-BY-4.0\u00a0-->"),
        ("<!-- SPDX-License-Identifier: CC-BY-4.0 -->", "<!--\u2003SPDX-License-Identifier:\u2003CC-BY-4.0\u2003-->"),
        ("| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` |", "|\u00a00\u00a0|\u00a0`0x0100`\u00a0|\u00a0`UNCP_W1_REG_MAGIC`\u00a0|"),
        ("`UNCP_W1_DVSEC_EXT_CAP_ID_MASK = 0x0000FFFFU` (`15:0`)", "`UNCP_W1_DVSEC_EXT_CAP_ID_MASK\u00a0=\u00a00x0000FFFFU`\u00a0(`15:0`)"),
        ("| `struct uncp_w1_dvsec` (28B, 4) |", "|\u00a0`struct uncp_w1_dvsec`\u00a0(24B,\u00a04)\u00a0|"),
    ]
    for idx, (old, new) in enumerate(cases):
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir()
        hdr, man, spec = _copy_fixture(case_dir)
        s_text = spec.read_text(encoding="utf-8")
        assert old in s_text, f"Anchor missing for case {idx}: {old!r}"
        spec.write_text(s_text.replace(old, new, 1), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Case {idx} unexpectedly passed"
        assert report["errors"], f"Case {idx} reported no errors"


def test_attempt9_origin_mismatched_non_copying_confirmation_fails(tmp_path: Path) -> None:
    """Gate 2 attempt 9: origin-mismatched non_copying_confirmation strings fail."""
    pci_only = "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline header format."
    plain = "Confirmed not copied from any commercial standard."

    d1 = tmp_path / "orig_with_pci"
    d1.mkdir()
    hdr1, man1, spec1 = _copy_fixture(d1)
    m1 = json.loads(man1.read_text(encoding="utf-8"))
    for f_entry in m1["files"]:
        if f_entry["path"] == "include/uncp_abi.h":
            f_entry["non_copying_confirmation"] = pci_only
    man1.write_text(json.dumps(m1, indent=2) + "\n", encoding="utf-8")
    h1 = hdr1.read_text(encoding="utf-8")
    old_file_conf = " * Non-copying confirmation: Confirmed not copied from any commercial standard.\n"
    assert old_file_conf in h1
    hdr1.write_text(
        h1.replace(old_file_conf, f" * Non-copying confirmation: {pci_only}\n", 1),
        encoding="utf-8",
    )
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any("ORIGIN_UNCP" in e or "ORIGINAL_UNCP" in e for e in report1["errors"]), report1["errors"]

    d2 = tmp_path / "pci_with_plain"
    d2.mkdir()
    hdr2, man2, spec2 = _copy_fixture(d2)
    m2 = json.loads(man2.read_text(encoding="utf-8"))
    old_field_conf = ""
    for s_entry in m2["structs"]:
        if s_entry["name"] == "uncp_w1_dvsec":
            for fld in s_entry["fields"]:
                if fld["name"] == "ext_cap_hdr":
                    old_field_conf = fld["non_copying_confirmation"]
                    fld["non_copying_confirmation"] = plain
    assert old_field_conf and old_field_conf != plain
    man2.write_text(json.dumps(m2, indent=2) + "\n", encoding="utf-8")
    h2 = hdr2.read_text(encoding="utf-8")
    hdr2.write_text(
        h2.replace(
            f" * Non-copying confirmation: {old_field_conf}",
            f" * Non-copying confirmation: {plain}",
            1,
        ),
        encoding="utf-8",
    )
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("PCI_SIG_BASELINE" in e for e in report2["errors"]), report2["errors"]


def test_attempt9_brief_case_insensitive_and_star_spacing_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 9: case-insensitive/spaced @brief metadata tokens and '*@brief' fail."""
    old_brief = " * @brief UNCP-W1 DVSEC structure revision number."
    bad_lines = [
        " * @brief origin: fake",
        " * @brief Origin : ORIGINAL_UNCP",
        " * @brief compat_shim",
        " * @brief Copied from NVMe spec",
        " *@brief compat_shim Clean-room",
    ]
    for idx, line in enumerate(bad_lines):
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir()
        hdr, man, spec = _copy_fixture(case_dir)
        h_text = hdr.read_text(encoding="utf-8")
        assert old_brief in h_text
        hdr.write_text(h_text.replace(old_brief, line, 1), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Line {line!r} unexpectedly passed"
        assert report["errors"], f"Line {line!r} reported no errors"


def test_attempt9_spec_3_10_swapped_category_constants_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 9: swapping constants between §3.10 categories fails."""
    hdr, man, spec = _copy_fixture(tmp_path)
    s_text = spec.read_text(encoding="utf-8")
    a = "`UNCP_W1_FEAT_FLR = (1U << 2)`"
    b = "`UNCP_W1_SLOT_FORMAT_V1 = 1U`"
    assert a in s_text and b in s_text
    sentinel = "__SWAP_SENTINEL__"
    swapped = s_text.replace(a, sentinel, 1).replace(b, a, 1).replace(sentinel, b, 1)
    spec.write_text(swapped, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("symbol mismatch" in e for e in report["errors"]), report["errors"]


def test_attempt9_spec_nul_zwsp_and_midfile_bom_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 9: NUL, ZWSP, and mid-file BOM in spec prose fail."""
    for idx, suffix in enumerate(("\x00", "\u200b\n", "\ufeff\n")):
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir()
        hdr, man, spec = _copy_fixture(case_dir)
        s_text = spec.read_text(encoding="utf-8")
        spec.write_text(s_text + suffix, encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Suffix {suffix!r} unexpectedly passed"
        assert any("forbidden control, invisible, or non-ASCII whitespace" in e for e in report["errors"]), report["errors"]


def test_attempt10_spec_indented_code_blocks_in_3_2_and_3_10_fail(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 10: 4-space and tab-indented lines in §3.2 and §3.10 fail."""
    cases = [
        ("| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` |", "    | 0 | `0x0100` | `UNCP_W1_REG_MAGIC` |"),
        ("| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` |", "\t| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` |"),
        ("- Slots (4):", "    - Slots (4):"),
        ("| `struct uncp_w1_dvsec` (28B, 4) |", "\t| `struct uncp_w1_dvsec` (28B, 4) |"),
    ]
    for idx, (old, new) in enumerate(cases):
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir()
        hdr, man, spec = _copy_fixture(case_dir)
        s_text = spec.read_text(encoding="utf-8")
        assert old in s_text, f"Anchor missing for case {idx}: {old!r}"
        spec.write_text(s_text.replace(old, new, 1), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Case {idx} unexpectedly passed"
        assert any("Forbidden leading indentation" in e for e in report["errors"]), report["errors"]


def test_attempt10_header_control_and_non_ascii_whitespace_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 10: header-wide non-ASCII whitespace and control characters fail."""
    spdx_line = " * SPDX-License-Identifier: Apache-2.0 OR MIT"
    design_anchor = " * Design note: Ground-up session-and-slot shared-memory wire protocol"
    mutations = [
        (spdx_line, spdx_line + "\u00a0"),
        (design_anchor, design_anchor + "\u3000"),
        ("#ifndef UNCP_ABI_H\n", "\x0c\n#ifndef UNCP_ABI_H\n"),
        ("#ifndef UNCP_ABI_H\n", "\x0b\n#ifndef UNCP_ABI_H\n"),
    ]
    for idx, (old, new) in enumerate(mutations):
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir()
        hdr, man, spec = _copy_fixture(case_dir)
        h_text = hdr.read_text(encoding="utf-8")
        assert old in h_text, f"Anchor missing for mutation {idx}: {old!r}"
        hdr.write_text(h_text.replace(old, new, 1), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Mutation {idx} unexpectedly passed"
        assert any(
            "Header contains forbidden control, invisible, or non-ASCII" in e
            for e in report["errors"]
        ), report["errors"]


def test_attempt10_case_insensitive_secondary_spdx_fails(tmp_path: Path) -> None:
    """Gate 2 attempt 10: secondary lowercase SPDX tags in spec and header Design note fail."""
    d1 = tmp_path / "spec_lower_spdx"
    d1.mkdir()
    hdr1, man1, spec1 = _copy_fixture(d1)
    s1 = spec1.read_text(encoding="utf-8")
    spec1.write_text(
        s1 + "\n<!-- spdx-license-identifier: GPL-3.0-only -->\n",
        encoding="utf-8",
    )
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any("exactly 1 SPDX-License-Identifier" in e for e in report1["errors"]), report1["errors"]

    d2 = tmp_path / "hdr_lower_spdx"
    d2.mkdir()
    hdr2, man2, spec2 = _copy_fixture(d2)
    token = "spdx-license-identifier: GPL-2.0. "
    h2 = hdr2.read_text(encoding="utf-8")
    old_note_prefix = " * Design note: "
    assert old_note_prefix in h2
    hdr2.write_text(
        h2.replace(old_note_prefix, old_note_prefix + token, 1),
        encoding="utf-8",
    )
    m2 = json.loads(man2.read_text(encoding="utf-8"))
    for f_entry in m2["files"]:
        if f_entry["path"] == "include/uncp_abi.h":
            f_entry["design_note"] = token + f_entry["design_note"]
    man2.write_text(json.dumps(m2, indent=2) + "\n", encoding="utf-8")
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("exactly 1 SPDX-License-Identifier" in e for e in report2["errors"]), report2["errors"]


def test_attempt10_spec_invisible_filler_codepoints_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 10: U+034F, U+2800, and U+3164 fillers in spec prose fail."""
    for idx, ch in enumerate(("\u034f", "\u2800", "\u3164")):
        case_dir = tmp_path / f"case_{idx}"
        case_dir.mkdir()
        hdr, man, spec = _copy_fixture(case_dir)
        s_text = spec.read_text(encoding="utf-8")
        spec.write_text(s_text + ch + "\n", encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Filler U+{ord(ch):04X} unexpectedly passed"
        assert any(
            f"U+{ord(ch):04X}" in e for e in report["errors"]
        ), report["errors"]


def test_attempt11_renamed_register_empty_reset_and_pci_sig_origin_fail(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 11: renamed §3.2 register with empty Reset Value and PCI_SIG_BASELINE register origin fail."""
    d1 = tmp_path / "rename_empty_reset"
    d1.mkdir()
    hdr1, man1, spec1 = _copy_fixture(d1)
    old_reg = "UNCP_W1_REG_MAGIC"
    new_reg = "UNCP_W1_REG_CUSTOM_ID"
    h1 = hdr1.read_text(encoding="utf-8")
    assert old_reg in h1
    hdr1.write_text(h1.replace(old_reg, new_reg, 1), encoding="utf-8")
    m1 = json.loads(man1.read_text(encoding="utf-8"))
    for entry in m1["registers"]:
        if entry["symbol"] == old_reg:
            entry["symbol"] = new_reg
    man1.write_text(json.dumps(m1, indent=2) + "\n", encoding="utf-8")
    s1 = spec1.read_text(encoding="utf-8")
    old_row = "| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` | 32 / RO | `0x31575055` | `ORIGINAL_UNCP` |"
    new_row = "| 0 | `0x0100` | `UNCP_W1_REG_CUSTOM_ID` | 32 / RO |  | `ORIGINAL_UNCP` |"
    assert old_row in s1
    spec1.write_text(s1.replace(old_row, new_row, 1), encoding="utf-8")
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any(
        "empty Reset Value" in e or "register set mismatch" in e
        for e in report1["errors"]
    ), report1["errors"]

    d2 = tmp_path / "reg_pci_sig_origin"
    d2.mkdir()
    hdr2, man2, spec2 = _copy_fixture(d2)
    h2 = hdr2.read_text(encoding="utf-8")
    old_doc = (
        " * Origin: ORIGINAL_UNCP\n"
        " * Design note: Placed at offset 0x0100 inside Block 0 to avoid any numeric overlap with NVMe or legacy BAR0 maps and corroborate surprise removal."
    )
    new_doc = (
        " * Origin: PCI_SIG_BASELINE\n"
        " * PCI-SIG reference: PCI Express Base Specification r6.0 §7.9.1 Vendor-Specific Extended Capability.\n"
        " * Design note: Placed at offset 0x0100 inside Block 0 to avoid any numeric overlap with NVMe or legacy BAR0 maps and corroborate surprise removal."
    )
    pci_conf = "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline header format."
    assert old_doc in h2
    h2_mod = h2.replace(old_doc, new_doc, 1)
    idx_reg = h2_mod.index("#define UNCP_W1_REG_MAGIC")
    doc_start = h2_mod.rindex("/**", 0, idx_reg)
    doc_end = h2_mod.index("*/", doc_start)
    reg_doc = h2_mod[doc_start:doc_end].replace(
        "Confirmed not copied from any commercial standard.",
        pci_conf,
        1,
    )
    h2_mod = h2_mod[:doc_start] + reg_doc + h2_mod[doc_end:]
    hdr2.write_text(h2_mod, encoding="utf-8")
    m2 = json.loads(man2.read_text(encoding="utf-8"))
    for entry in m2["registers"]:
        if entry["symbol"] == old_reg:
            entry["origin"] = "PCI_SIG_BASELINE"
            entry["pci_sig_reference"] = (
                "PCI Express Base Specification r6.0 §7.9.1 Vendor-Specific Extended Capability."
            )
            entry["non_copying_confirmation"] = pci_conf
    man2.write_text(json.dumps(m2, indent=2) + "\n", encoding="utf-8")
    s2 = spec2.read_text(encoding="utf-8")
    spec2.write_text(
        s2.replace(
            old_row,
            "| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` | 32 / RO | `0x31575055` | `PCI_SIG_BASELINE` |",
            1,
        ),
        encoding="utf-8",
    )
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("must have origin 'ORIGINAL_UNCP'" in e for e in report2["errors"]), report2["errors"]


def test_attempt11_doxygen_backslash_newline_splice_fails(tmp_path: Path) -> None:
    """Gate 2 attempt 11: trailing backslash-newline inside Doxygen @brief fails."""
    hdr, man, spec = _copy_fixture(tmp_path)
    h_text = hdr.read_text(encoding="utf-8")
    old_brief = " * @brief Feature flag: device guarantees non-tearing 32-bit atomic accesses to slot and event state words."
    assert old_brief in h_text
    hdr.write_text(h_text.replace(old_brief, old_brief + " \\", 1), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("forbidden backslash character" in e for e in report["errors"]), report["errors"]


def test_attempt11_role_mismatched_non_copying_confirmation_fails(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 11: cross-role non_copying_confirmation reuse fails."""
    vsec_conf = "Confirmed not copied from any commercial standard; its first two dwords adopt the cited PCI-SIG VSEC header baseline."
    plain_conf = "Confirmed not copied from any commercial standard."

    d1 = tmp_path / "vsec_conf_on_reg"
    d1.mkdir()
    hdr1, man1, spec1 = _copy_fixture(d1)
    h1 = hdr1.read_text(encoding="utf-8")
    idx_reg = h1.index("#define UNCP_W1_REG_MAGIC")
    doc_start = h1.rindex("/**", 0, idx_reg)
    doc_end = h1.index("*/", doc_start)
    h1_doc = h1[doc_start:doc_end].replace(plain_conf, vsec_conf, 1)
    hdr1.write_text(h1[:doc_start] + h1_doc + h1[doc_end:], encoding="utf-8")
    m1 = json.loads(man1.read_text(encoding="utf-8"))
    for entry in m1["registers"]:
        if entry["symbol"] == "UNCP_W1_REG_MAGIC":
            entry["non_copying_confirmation"] = vsec_conf
    man1.write_text(json.dumps(m1, indent=2) + "\n", encoding="utf-8")
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any("plain ORIGINAL_UNCP non-copying confirmation" in e for e in report1["errors"]), report1["errors"]

    d2 = tmp_path / "mask_conf_on_class"
    d2.mkdir()
    hdr2, man2, spec2 = _copy_fixture(d2)
    class_conf = "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline class identifier."
    mask_conf = "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline bitfield mask."
    h2 = hdr2.read_text(encoding="utf-8")
    idx_c = h2.index("#define UNCP_W1_PCIE_CLASS_ACCEL")
    c_start = h2.rindex("/**", 0, idx_c)
    c_end = h2.index("*/", c_start)
    c_doc = h2[c_start:c_end].replace(class_conf, mask_conf, 1)
    hdr2.write_text(h2[:c_start] + c_doc + h2[c_end:], encoding="utf-8")
    m2 = json.loads(man2.read_text(encoding="utf-8"))
    for entry in m2["bitfields_and_constants"]:
        if entry["symbol"] == "UNCP_W1_PCIE_CLASS_ACCEL":
            entry["non_copying_confirmation"] = mask_conf
    man2.write_text(json.dumps(m2, indent=2) + "\n", encoding="utf-8")
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("UNCP_W1_PCIE_CLASS_ACCEL" in e and "exact canonical non-copying confirmation" in e for e in report2["errors"]), report2["errors"]


def test_attempt12_unpinned_origin_relabeling_fails(tmp_path: Path) -> None:
    """Gate 2 attempt 12: relabeling ORIGINAL_UNCP file, struct, or constant to PCI_SIG_BASELINE fails."""
    pci_ref = "PCI Express Base Specification r6.0 §7.9.1 Vendor-Specific Extended Capability."
    pci_conf = "Confirmed not copied from any commercial standard; adopts only the cited PCI-SIG baseline class identifier."

    d1 = tmp_path / "const_relabel"
    d1.mkdir()
    hdr1, man1, spec1 = _copy_fixture(d1)
    h1 = hdr1.read_text(encoding="utf-8")
    idx_m = h1.index("#define UNCP_W1_MAGIC ")
    ds = h1.rindex("/**", 0, idx_m)
    de = h1.index("*/", ds)
    m_doc = (
        h1[ds:de]
        .replace(
            " * Origin: ORIGINAL_UNCP\n",
            f" * Origin: PCI_SIG_BASELINE\n * PCI-SIG reference: {pci_ref}\n",
            1,
        )
        .replace(
            "Confirmed not copied from any commercial standard.",
            pci_conf,
            1,
        )
    )
    hdr1.write_text(h1[:ds] + m_doc + h1[de:], encoding="utf-8")
    m1 = json.loads(man1.read_text(encoding="utf-8"))
    for entry in m1["bitfields_and_constants"]:
        if entry["symbol"] == "UNCP_W1_MAGIC":
            entry["origin"] = "PCI_SIG_BASELINE"
            entry["pci_sig_reference"] = pci_ref
            entry["non_copying_confirmation"] = pci_conf
    man1.write_text(json.dumps(m1, indent=2) + "\n", encoding="utf-8")
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any("origin must be 'ORIGINAL_UNCP'" in e for e in report1["errors"]), report1["errors"]

    d2 = tmp_path / "file_relabel"
    d2.mkdir()
    hdr2, man2, spec2 = _copy_fixture(d2)
    m2 = json.loads(man2.read_text(encoding="utf-8"))
    for entry in m2["files"]:
        if entry["path"] == "uncp-v1.0.md":
            entry["origin"] = "PCI_SIG_BASELINE"
            entry["pci_sig_reference"] = pci_ref
    man2.write_text(json.dumps(m2, indent=2) + "\n", encoding="utf-8")
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("file:uncp-v1.0.md" in e and "origin must be 'ORIGINAL_UNCP'" in e for e in report2["errors"]), report2["errors"]

    d3 = tmp_path / "struct_relabel"
    d3.mkdir()
    hdr3, man3, spec3 = _copy_fixture(d3)
    h3 = hdr3.read_text(encoding="utf-8")
    idx_s = h3.index("struct uncp_w1_dvsec {")
    ds3 = h3.rindex("/**", 0, idx_s)
    de3 = h3.index("*/", ds3)
    s_doc = h3[ds3:de3].replace(
        " * Origin: ORIGINAL_UNCP\n",
        f" * Origin: PCI_SIG_BASELINE\n * PCI-SIG reference: {pci_ref}\n",
        1,
    )
    hdr3.write_text(h3[:ds3] + s_doc + h3[de3:], encoding="utf-8")
    m3 = json.loads(man3.read_text(encoding="utf-8"))
    for entry in m3["structs"]:
        if entry["name"] == "uncp_w1_dvsec":
            entry["origin"] = "PCI_SIG_BASELINE"
            entry["pci_sig_reference"] = pci_ref
    man3.write_text(json.dumps(m3, indent=2) + "\n", encoding="utf-8")
    passed3, report3 = verify(hdr3, man3, spec3)
    assert not passed3
    assert any("struct:uncp_w1_dvsec" in e and "origin must be 'ORIGINAL_UNCP'" in e for e in report3["errors"]), report3["errors"]


def test_attempt12_missing_brief_in_doxygen_fails(tmp_path: Path) -> None:
    """Gate 2 attempt 12: removing @brief from a macro or file docstring fails."""
    lines_to_drop = [
        " * @brief UNCP-W1 DVSEC structure revision number.\n",
        " * @brief Redesigned UNCP Wire Protocol v1 (UNCP-W1) C11 binary wire ABI definitions.\n",
    ]
    for idx, line in enumerate(lines_to_drop):
        d = tmp_path / f"case_{idx}"
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        h = hdr.read_text(encoding="utf-8")
        assert line in h
        hdr.write_text(h.replace(line, "", 1), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed
        assert any("Missing required '@brief'" in e for e in report["errors"]), report["errors"]


def test_attempt12_legacy_uncp_v02_v03_magics_and_ids_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 12: substituting legacy UNCP v0.2/v0.3 magics and IDs 3-way fails."""
    cases = [
        ("UNCP_W1_DVSEC_ID", "0x0001U", "0x554EU"),
        ("UNCP_W1_PROTO_VERSION", "0x00010000U", "0x00000300U"),
        ("UNCP_W1_MAGIC", "0x31575055U", "0x47504355U"),
    ]
    for idx, (sym, old_val, new_val) in enumerate(cases):
        d = tmp_path / f"case_{idx}"
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        h = hdr.read_text(encoding="utf-8")
        old_assign = f"{sym} = {old_val}"
        old_def_suffix = f" {old_val}\n"
        assert old_def_suffix in h
        hdr.write_text(h.replace(old_def_suffix, f" {new_val}\n", 1), encoding="utf-8")
        m = json.loads(man.read_text(encoding="utf-8"))
        for entry in m["bitfields_and_constants"]:
            if entry["symbol"] == sym:
                entry["value"] = new_val
        man.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        s = spec.read_text(encoding="utf-8")
        assert old_assign in s
        spec.write_text(s.replace(old_assign, f"{sym} = {new_val}", 1), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Legacy value {new_val} on {sym} unexpectedly passed"
        assert any("Anti-cribbing violation" in e for e in report["errors"]), report["errors"]


def test_attempt12_reordered_manifest_and_spec_fields_vs_header_fails(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 12: reordering fields in manifest and spec §3.10 vs header fails."""
    hdr, man, spec = _copy_fixture(tmp_path)
    m = json.loads(man.read_text(encoding="utf-8"))
    for entry in m["structs"]:
        if entry["name"] == "uncp_w1_resp_hdr":
            f0, f1 = entry["fields"][0], entry["fields"][1]
            entry["fields"][0], entry["fields"][1] = f1, f0
    man.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    s = spec.read_text(encoding="utf-8")
    old_row = "| `struct uncp_w1_resp_hdr` (24B, 8) | `@0 session_id: uint64_t (8)`, `@8 request_id: uint64_t (8)`, `@16 outcome: uint32_t (4)`, `@20 detail_code: uint32_t (4)` |"
    new_row = "| `struct uncp_w1_resp_hdr` (24B, 8) | `@8 request_id: uint64_t (8)`, `@0 session_id: uint64_t (8)`, `@16 outcome: uint32_t (4)`, `@20 detail_code: uint32_t (4)` |"
    assert old_row in s
    spec.write_text(s.replace(old_row, new_row, 1), encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Field order mismatch" in e for e in report["errors"]), report["errors"]


def test_attempt12_contradictory_design_note_and_brief_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 12: contradictory 'copied' in Design note and 'not clean-room' in @brief fail."""
    d1 = tmp_path / "copied_design_note"
    d1.mkdir()
    hdr1, man1, spec1 = _copy_fixture(d1)
    old_dn = "Unique magic value verified in both PCIe DVSEC discovery and BAR0 offset 0x0100 to reject legacy v0.2/v0.3 devices."
    bad_dn = "Copied directly from commercial NVMe standard draft without clean-room review."
    h1 = hdr1.read_text(encoding="utf-8")
    assert old_dn in h1
    hdr1.write_text(h1.replace(old_dn, bad_dn, 1), encoding="utf-8")
    m1 = json.loads(man1.read_text(encoding="utf-8"))
    for entry in m1["bitfields_and_constants"]:
        if entry["symbol"] == "UNCP_W1_MAGIC":
            entry["design_note"] = bad_dn
    man1.write_text(json.dumps(m1, indent=2) + "\n", encoding="utf-8")
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any("contradictory provenance claim" in e for e in report1["errors"]), report1["errors"]

    d2 = tmp_path / "not_clean_room_brief"
    d2.mkdir()
    hdr2, man2, spec2 = _copy_fixture(d2)
    h2 = hdr2.read_text(encoding="utf-8")
    old_b = " * @brief UNCP-W1 DVSEC structure revision number."
    assert old_b in h2
    hdr2.write_text(
        h2.replace(old_b, " * @brief UNCP-W1 DVSEC revision (not clean-room; unverified draft).", 1),
        encoding="utf-8",
    )
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("Forbidden metadata token(s)" in e for e in report2["errors"]), report2["errors"]


def test_attempt12_direct_crlf_spec_table_and_3_10_parsers_succeed() -> None:
    """Gate 2 attempt 12: direct CRLF calls to §3.2 and §3.10 parsers succeed."""
    crlf_spec = REAL_SPEC.read_text(encoding="utf-8").replace("\n", "\r\n")
    rows, reg_errs = parse_spec_register_table(crlf_spec)
    assert reg_errs == [], reg_errs
    assert len(rows) == 39
    consts, _brs, structs, s310_errs = parse_spec_section_3_10(crlf_spec)
    assert s310_errs == [], s310_errs
    assert len(consts) == 86
    assert len(structs) == 13


def test_attempt13_empty_spec_spdx_comment_fails(tmp_path: Path) -> None:
    """Gate 2 attempt 13: empty spec SPDX HTML comments fail closed."""
    old_line = "<!-- SPDX-License-Identifier: CC-BY-4.0 -->"
    for idx, empty_line in enumerate(
        (
            "<!-- SPDX-License-Identifier: -->",
            "<!-- SPDX-License-Identifier:  -->",
            "<!-- SPDX-License-Identifier:\t -->",
        )
    ):
        d = tmp_path / f"case_{idx}"
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        s = spec.read_text(encoding="utf-8")
        assert s.startswith(old_line)
        spec.write_text(s.replace(old_line, empty_line, 1), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Empty SPDX line {empty_line!r} unexpectedly passed"
        assert any("must not be empty" in e for e in report["errors"]), report["errors"]


def test_attempt13_degenerate_brief_stubs_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 13: punctuation-only or single-character @brief stubs fail."""
    old_brief = " * @brief UNCP-W1 DVSEC structure revision number."
    for idx, bad_brief in enumerate(
        (" * @brief .", " * @brief -", " * @brief x", ' * @brief ""')
    ):
        d = tmp_path / f"case_{idx}"
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        h = hdr.read_text(encoding="utf-8")
        assert old_brief in h
        hdr.write_text(h.replace(old_brief, bad_brief, 1), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Degenerate @brief {bad_brief!r} unexpectedly passed"
        assert any("Doxygen @brief" in e for e in report["errors"]), report["errors"]


def test_attempt13_direct_spec_parsers_reject_control_and_nbsp_whitespace() -> None:
    """Gate 2 attempt 13: direct §3.2 and §3.10 parser calls reject \\x0b, \\x0c, and \\u00a0."""
    base_spec = REAL_SPEC.read_text(encoding="utf-8")
    row_anchor = "| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` |"
    s310_anchor = "- Slots (4):"
    assert row_anchor in base_spec and s310_anchor in base_spec
    for ch in ("\x0b", "\x0c", "\u00a0"):
        m1 = base_spec.replace(row_anchor, ch + row_anchor, 1)
        _rows, reg_errs = parse_spec_register_table(m1)
        assert any(
            "forbidden control, invisible, or non-ASCII whitespace" in e
            for e in reg_errs
        ), reg_errs
        m2 = base_spec.replace(s310_anchor, ch + s310_anchor, 1)
        _c, _b, _s, s310_errs = parse_spec_section_3_10(m2)
        assert any(
            "forbidden control, invisible, or non-ASCII whitespace" in e
            for e in s310_errs
        ), s310_errs


def test_attempt14_pci_sig_reference_contradictions_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 14: contradictory 'copied' claims in PCI-SIG reference fail."""
    hdr, man, spec = _copy_fixture(tmp_path)
    old_ref = "PCI Code and ID Assignment Specification, Base Class 12h (Processing Accelerators), Sub-Class 00h, Interface 00h."
    bad_ref = "Copied from NVMe commercial standard, Base Class 12h (Processing Accelerators)."
    h = hdr.read_text(encoding="utf-8")
    assert old_ref in h
    hdr.write_text(h.replace(old_ref, bad_ref, 1), encoding="utf-8")
    m = json.loads(man.read_text(encoding="utf-8"))
    for entry in m["bitfields_and_constants"]:
        if entry["symbol"] == "UNCP_W1_PCIE_CLASS_ACCEL":
            entry["pci_sig_reference"] = bad_ref
    man.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any(
        "PCI-SIG reference" in e or "pci_sig_reference" in e for e in report["errors"]
    ), report["errors"]


def test_attempt14_not_clean_room_hyphen_and_space_variants_fail(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 14: 'Not-clean-room' and 'Not clean room' variants fail in @brief and Design note."""
    old_brief = " * @brief UNCP-W1 DVSEC structure revision number."
    old_dn = "Starts at revision 1 for the DVSEC-based UNCP-W1 discovery layout."
    for idx, phrase in enumerate(("Not-clean-room", "Not clean room")):
        d1 = tmp_path / f"brief_{idx}"
        d1.mkdir()
        hdr1, man1, spec1 = _copy_fixture(d1)
        h1 = hdr1.read_text(encoding="utf-8")
        assert old_brief in h1
        hdr1.write_text(
            h1.replace(old_brief, f" * @brief UNCP-W1 DVSEC revision ({phrase} draft).", 1),
            encoding="utf-8",
        )
        passed1, report1 = verify(hdr1, man1, spec1)
        assert not passed1, f"@brief phrase {phrase!r} unexpectedly passed"
        assert any("Forbidden metadata token(s)" in e for e in report1["errors"]), report1["errors"]

        d2 = tmp_path / f"dn_{idx}"
        d2.mkdir()
        hdr2, man2, spec2 = _copy_fixture(d2)
        bad_dn = f"{phrase} placeholder note for VSEC structure revision number."
        h2 = hdr2.read_text(encoding="utf-8")
        assert old_dn in h2
        hdr2.write_text(h2.replace(old_dn, bad_dn, 1), encoding="utf-8")
        m2 = json.loads(man2.read_text(encoding="utf-8"))
        for entry in m2["bitfields_and_constants"]:
            if entry["symbol"] == "UNCP_W1_DVSEC_REV":
                entry["design_note"] = bad_dn
        man2.write_text(json.dumps(m2, indent=2) + "\n", encoding="utf-8")
        passed2, report2 = verify(hdr2, man2, spec2)
        assert not passed2, f"Design note phrase {phrase!r} unexpectedly passed"
        assert any("contradictory provenance claim" in e for e in report2["errors"]), report2["errors"]


def test_attempt14_synchronized_spdx_relabeling_to_proprietary_fails(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 14: synchronized SPDX relabeling to PROPRIETARY fails for header and spec."""
    d1 = tmp_path / "hdr_proprietary"
    d1.mkdir()
    hdr1, man1, spec1 = _copy_fixture(d1)
    h1 = hdr1.read_text(encoding="utf-8")
    assert "Apache-2.0 OR MIT" in h1
    hdr1.write_text(h1.replace("Apache-2.0 OR MIT", "PROPRIETARY", 1), encoding="utf-8")
    m1 = json.loads(man1.read_text(encoding="utf-8"))
    for entry in m1["files"]:
        if entry["path"] == "include/uncp_abi.h":
            entry["spdx_license"] = "PROPRIETARY"
    man1.write_text(json.dumps(m1, indent=2) + "\n", encoding="utf-8")
    passed1, report1 = verify(hdr1, man1, spec1)
    assert not passed1
    assert any("spdx_license must be 'Apache-2.0 OR MIT'" in e for e in report1["errors"]), report1["errors"]

    d2 = tmp_path / "spec_proprietary"
    d2.mkdir()
    hdr2, man2, spec2 = _copy_fixture(d2)
    s2 = spec2.read_text(encoding="utf-8")
    assert s2.startswith("<!-- SPDX-License-Identifier: CC-BY-4.0 -->")
    spec2.write_text(s2.replace("CC-BY-4.0", "PROPRIETARY", 1), encoding="utf-8")
    m2 = json.loads(man2.read_text(encoding="utf-8"))
    for entry in m2["files"]:
        if entry["path"] == "uncp-v1.0.md":
            entry["spdx_license"] = "PROPRIETARY"
    man2.write_text(json.dumps(m2, indent=2) + "\n", encoding="utf-8")
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("spdx_license must be 'CC-BY-4.0'" in e for e in report2["errors"]), report2["errors"]


def test_attempt15_underscore_and_non_clean_room_contradictions_fail(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 15: snake_case/non-clean-room/compat_shim_wrapper contradictions fail."""
    old_brief = " * @brief UNCP-W1 DVSEC structure revision number."
    old_dn = "Starts at revision 1 for the DVSEC-based UNCP-W1 discovery layout."
    old_ref = "PCI Code and ID Assignment Specification, Base Class 12h (Processing Accelerators), Sub-Class 00h, Interface 00h."
    brief_bad = (
        "copied_from_NVMe specification revision",
        "not_clean_room draft revision header",
        "non-clean-room draft revision header",
        "compat_shim_wrapper revision header",
    )
    for idx, phrase in enumerate(brief_bad):
        d = tmp_path / f"brief_{idx}"
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        h = hdr.read_text(encoding="utf-8")
        assert old_brief in h
        hdr.write_text(h.replace(old_brief, f" * @brief {phrase}", 1), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"@brief {phrase!r} unexpectedly passed"
        assert any("Forbidden metadata token(s)" in e for e in report["errors"]), report["errors"]

    for idx, phrase in enumerate(
        (
            "copied_from_NVMe commercial spec draft.",
            "not_clean_room draft for wire protocol.",
            "non-clean-room draft for wire protocol.",
            "compat_shim_wrapper for wire protocol.",
        )
    ):
        d = tmp_path / f"dn_{idx}"
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        h = hdr.read_text(encoding="utf-8")
        assert old_dn in h
        hdr.write_text(h.replace(old_dn, phrase, 1), encoding="utf-8")
        m = json.loads(man.read_text(encoding="utf-8"))
        for entry in m["bitfields_and_constants"]:
            if entry["symbol"] == "UNCP_W1_DVSEC_REV":
                entry["design_note"] = phrase
        man.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"design_note {phrase!r} unexpectedly passed"
        assert any("contradictory provenance claim" in e for e in report["errors"]), report["errors"]

    df = tmp_path / "file_spec_dn"
    df.mkdir()
    hdr_f, man_f, spec_f = _copy_fixture(df)
    m_f = json.loads(man_f.read_text(encoding="utf-8"))
    for entry in m_f["files"]:
        if entry["path"] == "uncp-v1.0.md":
            entry["design_note"] = "copied_from_NVMe specification; not_clean_room non-clean-room draft."
    man_f.write_text(json.dumps(m_f, indent=2) + "\n", encoding="utf-8")
    passed_f, report_f = verify(hdr_f, man_f, spec_f)
    assert not passed_f
    assert any("contradictory provenance claim" in e for e in report_f["errors"]), report_f["errors"]

    dr = tmp_path / "pci_ref"
    dr.mkdir()
    hdr_r, man_r, spec_r = _copy_fixture(dr)
    bad_ref = "copied_from_NVMe specification; not_clean_room non-clean-room reference."
    h_r = hdr_r.read_text(encoding="utf-8")
    assert old_ref in h_r
    hdr_r.write_text(h_r.replace(old_ref, bad_ref, 1), encoding="utf-8")
    m_r = json.loads(man_r.read_text(encoding="utf-8"))
    for entry in m_r["bitfields_and_constants"]:
        if entry["symbol"] == "UNCP_W1_PCIE_CLASS_ACCEL":
            entry["pci_sig_reference"] = bad_ref
    man_r.write_text(json.dumps(m_r, indent=2) + "\n", encoding="utf-8")
    passed_r, report_r = verify(hdr_r, man_r, spec_r)
    assert not passed_r
    assert any("contradictory provenance claim" in e for e in report_r["errors"]), report_r["errors"]


def test_attempt15_direct_parsers_catch_complex_inline_link_shadow_headings() -> None:
    """Gate 2 attempt 15: direct §3.2 and §3.10 parsers catch nested-paren, escaped, and quoted-title link headings."""
    base_spec = REAL_SPEC.read_text(encoding="utf-8")
    for sec in ("2", "10"):
        payloads = (
            f"### 3[](http://x.com/a(b(c))d).{sec} Shadow",
            rf"### 3[](http://x.com/a\)b).{sec} Shadow",
            f'### 3[](http://x.com "a)b").{sec} Shadow',
        )
        for p in payloads:
            mutated = base_spec + "\n" + p + "\n"
            if sec == "2":
                _rows, errs = parse_spec_register_table(mutated)
            else:
                _c, _b, _s, errs = parse_spec_section_3_10(mutated)
            assert errs, f"Direct parser missed shadow heading: {p!r}"


def test_attempt16_brief_snake_case_metadata_tags_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 16: snake_case/separator metadata-tag injection in @brief fails."""
    old_brief = " * @brief UNCP-W1 DVSEC structure revision number."
    bad_tags = (
        "pci_sig_reference: fake baseline citation",
        "PCI-SIG_reference: fake baseline citation",
        "PCI SIG reference: fake baseline citation",
        "design_note: forged nested tag note",
        "non_copying_confirmation: forged tag note",
        "non_copying-confirmation: forged tag note",
        "spdx_license_identifier: GPL-3.0-only",
        "spdx license identifier: GPL-3.0-only",
    )
    for idx, phrase in enumerate(bad_tags):
        d = tmp_path / f"case_{idx}"
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        h = hdr.read_text(encoding="utf-8")
        assert old_brief in h
        hdr.write_text(h.replace(old_brief, f" * @brief {phrase}", 1), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"@brief {phrase!r} unexpectedly passed"
        assert any("Forbidden metadata token(s)" in e for e in report["errors"]), report["errors"]


def test_attempt16_unseparated_notcleanroom_variants_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 16: unseparated notcleanroom/noncleanroom variants fail in @brief and Design note."""
    old_brief = " * @brief UNCP-W1 DVSEC structure revision number."
    old_dn = "Starts at revision 1 for the DVSEC-based UNCP-W1 discovery layout."
    variants = (
        "notcleanroom",
        "noncleanroom",
        "not-cleanroom",
        "non-cleanroom",
        "notclean_room",
    )
    for idx, tok in enumerate(variants):
        db = tmp_path / f"brief_{idx}"
        db.mkdir()
        hdr_b, man_b, spec_b = _copy_fixture(db)
        h_b = hdr_b.read_text(encoding="utf-8")
        assert old_brief in h_b
        hdr_b.write_text(
            h_b.replace(old_brief, f" * @brief UNCP-W1 DVSEC {tok} revision draft.", 1),
            encoding="utf-8",
        )
        pb, rb = verify(hdr_b, man_b, spec_b)
        assert not pb, f"@brief {tok!r} unexpectedly passed"
        assert any("Forbidden metadata token(s)" in e for e in rb["errors"]), rb["errors"]

        dd = tmp_path / f"dn_{idx}"
        dd.mkdir()
        hdr_d, man_d, spec_d = _copy_fixture(dd)
        bad_dn = f"Uses {tok} layout for VSEC structure revision number."
        h_d = hdr_d.read_text(encoding="utf-8")
        assert old_dn in h_d
        hdr_d.write_text(h_d.replace(old_dn, bad_dn, 1), encoding="utf-8")
        m_d = json.loads(man_d.read_text(encoding="utf-8"))
        for entry in m_d["bitfields_and_constants"]:
            if entry["symbol"] == "UNCP_W1_DVSEC_REV":
                entry["design_note"] = bad_dn
        man_d.write_text(json.dumps(m_d, indent=2) + "\n", encoding="utf-8")
        pd, rd = verify(hdr_d, man_d, spec_d)
        assert not pd, f"Design note {tok!r} unexpectedly passed"
        assert any("contradictory provenance claim" in e for e in rd["errors"]), rd["errors"]


def test_attempt16_embedded_metadata_tags_in_design_note_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 16: embedded metadata tags inside Design note fail."""
    old_dn = "Starts at revision 1 for the DVSEC-based UNCP-W1 discovery layout."
    payloads = (
        "Origin: PCI_SIG_BASELINE forged tag inside revision design note.",
        "PCI-SIG reference: fake baseline citation inside revision design note.",
        "Non-copying confirmation: fake override inside revision design note.",
        "design_note: forged nested tag inside revision design note.",
        "pci_sig_reference: forged citation inside revision design note.",
        "non_copying_confirmation: forged tag inside revision design note.",
    )
    for idx, bad_dn in enumerate(payloads):
        d = tmp_path / f"case_{idx}"
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        h = hdr.read_text(encoding="utf-8")
        assert old_dn in h
        hdr.write_text(h.replace(old_dn, bad_dn, 1), encoding="utf-8")
        m = json.loads(man.read_text(encoding="utf-8"))
        for entry in m["bitfields_and_constants"]:
            if entry["symbol"] == "UNCP_W1_DVSEC_REV":
                entry["design_note"] = bad_dn
        man.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Embedded tag {bad_dn!r} unexpectedly passed"
        assert any("contradictory provenance claim" in e for e in report["errors"]), report["errors"]


def test_attempt16_commonmark_inline_link_destinations_and_direct_parsers() -> None:
    """Gate 2 attempt 16: CommonMark §6.3 inline-link stripping and direct parsers reject complex shadow headings."""
    assert _strip_markdown_links("[foo](<https://example.com/a) 3.2>)") == "foo"
    assert (
        _strip_markdown_links("[foo](https://example.com/it's) bar") == "foo bar"
    )
    assert (
        _strip_markdown_links('[foo](https://example.com/a (title " x))') == "foo"
    )
    base_spec = REAL_SPEC.read_text(encoding="utf-8")
    for sec in ("2", "10"):
        payloads = (
            f"### 3[](http://x.com/it's).{sec} Shadow",
            f'### 3[](http://x.com/a"b).{sec} Shadow',
            f'### 3[](http://x.com (t " x)).{sec} Shadow',
            f"### 3[](http://x.com/a<b).{sec} [k](http://y.com/c>d) Shadow",
            f"### 3[](http://x.com/<script>).{sec} Shadow",
            f"### 3[](http://x.com/<!--).{sec} Shadow",
        )
        for p in payloads:
            mutated = base_spec + "\n" + p + "\n"
            if sec == "2":
                _rows, errs = parse_spec_register_table(mutated)
            else:
                _c, _b, _s, errs = parse_spec_section_3_10(mutated)
            assert errs, f"Direct parser missed shadow heading: {p!r}"


def test_attempt17_commonmark_paren_title_unescaped_open_paren() -> None:
    """Gate 2 attempt 17: unescaped '(' inside parenthesized titles is not stripped as a link."""
    assert _strip_markdown_links("[foo](url (a(3.2)))") == "foo(url (a(3.2)))"
    assert _find_section_headings("## [foo](url (a(3.2)))", "3.2")
    assert _find_section_headings("## [foo](<url> (a(3.2)))", "3.2")
    assert _find_section_headings("### 3[foo](http://x.com (a(3.2))).2 Shadow", "3.2")


def test_attempt17_commonmark_angle_dest_escaped_newline() -> None:
    """Gate 2 attempt 17: backslash-newline inside '<...>' angle destinations is rejected."""
    assert _strip_markdown_links("[foo](<a\\\n3.2>)") == "foo(<a\\\n3.2>)"
    assert not _find_section_headings("## [foo](<a\\\n3.2>)", "3.2")
    assert _find_section_headings("[foo](<a\\\n3.2>)\n---", "3.2")


def test_attempt17_commonmark_nested_bracket_link_labels() -> None:
    """Gate 2 attempt 17: balanced nested bracket link labels strip destinations at any depth."""
    assert (
        _strip_markdown_links("[foo [bar]](https://example.com/3.2)") == "foo bar"
    )
    assert (
        _strip_markdown_links("![foo [bar]](https://example.com/3.2)") == "foo bar"
    )
    assert (
        _strip_markdown_links("[3.2 [bar]](https://example.com/x)") == "3.2 bar"
    )
    deep_heading = "## [foo [bar [baz [a [b [c [d]]]]]]](https://example.com/3.2)"
    assert not _find_section_headings(deep_heading, "3.2")


def test_attempt17_duplicate_empty_c11_guard_fails(tmp_path: Path) -> None:
    """Gate 2 attempt 17: duplicate empty C11 _Static_assert guard blocks are rejected."""
    hdr, man, spec = _copy_fixture(tmp_path)
    text = hdr.read_text(encoding="utf-8")
    guard_block = (
        "\n#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)\n#endif\n"
    )
    target = "#endif\n"
    assert text.endswith(target)
    mutated = text[: -len(target)] + guard_block + target
    hdr.write_text(mutated, encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any(
        "Expected exactly 1 C11 _Static_assert guard block, found 2." in err
        for err in report["errors"]
    ), report["errors"]


def test_attempt18_commonmark_escaped_brackets_and_literal_close_bracket() -> None:
    """Gate 2 attempt 18: escaped '[' and literal ']' preserve section numbers in heading scans."""
    assert _find_section_headings(r"### \[x](y)3.2", "3.2")
    assert _find_section_headings(r"### \\\[x](y)3.2", "3.2")
    assert _find_section_headings(r"### \[x](y)3.10", "3.10")
    assert _find_section_headings("\\[x](y)3.2\n---", "3.2")
    assert _find_section_headings(r"### !\[x](y)3.2", "3.2")
    assert _find_section_headings(r"### [x\]](y)3.2", "3.2")
    assert _find_section_headings("### [x]3.2", "3.2")


def test_attempt18_commonmark_title_blank_line_and_dest_control_char() -> None:
    """Gate 2 attempt 18: blank lines in titles and control chars in bare destinations fail link parsing."""
    blank_title = '[x](y "a\n\nb") 3.2'
    assert _strip_inline_links_once(blank_title) == blank_title
    ctrl_dest = "[x](a\x01b) 3.2"
    assert _strip_inline_links_once(ctrl_dest) == ctrl_dest
    del_dest = "[x](a\x7fb) 3.2"
    assert _strip_inline_links_once(del_dest) == del_dest


def test_attempt18_direct_spec_parsers_preserve_structure_errors() -> None:
    """Gate 2 attempt 18: direct §3.2 and §3.10 parsers retain structure errors when exact heading is absent."""
    base_spec = REAL_SPEC.read_text(encoding="utf-8")
    mutated_32 = (
        base_spec.replace(
            EXPECTED_SPEC_3_2_HEADING,
            "### 3.2 Altered Register Map",
            1,
        )
        + "\x07"
    )
    rows, errs_32 = parse_spec_register_table(mutated_32)
    assert rows == {}
    assert any("missing exact canonical §3.2 BAR0 heading line." in e for e in errs_32), errs_32
    assert any("U+0007" in e for e in errs_32), errs_32

    mutated_310 = (
        base_spec.replace(
            EXPECTED_SPEC_3_10_HEADING,
            "### 3.10 Altered Inventory",
            1,
        )
        + "\x07"
    )
    consts, bits, structs, errs_310 = parse_spec_section_3_10(mutated_310)
    assert consts == {} and bits == {} and structs == {}
    assert any("missing exact canonical §3.10 heading line." in e for e in errs_310), errs_310
    assert any("U+0007" in e for e in errs_310), errs_310


def test_attempt19_unclosed_angle_bracket_not_swallowed() -> None:
    """Gate 2 attempt 19: HTMLParser unclosed '<' remainder is preserved in heading scans."""
    assert _strip_html_text("### [x](<a<b) 3.2") == "### [x](<a<b) 3.2"
    assert _strip_html_text("### <a 3.2") == "### <a 3.2"
    assert _find_section_headings("### [x](<a<b) 3.2", "3.2")
    assert _find_section_headings("### <a 3.2", "3.2")
    assert _find_section_headings("### <foo/bar 3.2", "3.2")


def test_attempt19_commonmark_link_whitespace_and_blank_lines() -> None:
    """Gate 2 attempt 19: CommonMark §6.3 rejects blank lines and allows single leading EOL."""
    for bad in (
        '[x](url\n\n"t") 3.2',
        '[x](url\n \n"t") 3.2',
        '[x](url "t"\n\n) 3.2',
        "[x](url\n\n) 3.2",
    ):
        assert _strip_inline_links_once(bad) == bad, f"Unexpectedly stripped {bad!r}"
    assert _strip_inline_links_once("[x](\nurl) 3.2") == "x 3.2"
    assert not _find_section_headings("[a](\nhttps://example.com/3.2)\n---", "3.2")


def test_attempt19_commonmark_code_spans_nested_links_and_ref_links() -> None:
    """Gate 2 attempt 19: §6.1 code spans, §6.3 nested links, and §6.5 escaped/undefined ref links."""
    assert _strip_inline_links_once("`[a](b)` 3.2") == "`[a](b)` 3.2"
    assert _find_section_headings("### `[x](3.2)`", "3.2")
    assert _find_section_headings("### [x `](3.2)` y](http://y)", "3.2")
    assert _strip_inline_links_once("[a [b](c)](d) 3.2") == "[a b](d) 3.2"
    assert _find_section_headings("### [a [b](http://x)](http://y/3.2)", "3.2")
    assert _find_section_headings("### [foo][3.2]", "3.2")
    assert _strip_markdown_links(r"[a\]b][3.2]") == r"a\]b"


def test_attempt19_provenance_slash_separators_and_copy_pasted_fail(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 19: slash-separated provenance tags and copy-pasted claims fail verify()."""
    old_brief = " * @brief UNCP-W1 DVSEC structure revision number."
    old_dn = "Starts at revision 1 for the DVSEC-based UNCP-W1 discovery layout."
    for idx, phrase in enumerate(("not/clean/room", "compat/shim", "copy-pasted")):
        db = tmp_path / f"brief_{idx}"
        db.mkdir()
        hdr_b, man_b, spec_b = _copy_fixture(db)
        h_b = hdr_b.read_text(encoding="utf-8")
        assert old_brief in h_b
        hdr_b.write_text(
            h_b.replace(old_brief, f" * @brief UNCP-W1 DVSEC revision ({phrase}).", 1),
            encoding="utf-8",
        )
        pb, rb = verify(hdr_b, man_b, spec_b)
        assert not pb, f"@brief {phrase!r} unexpectedly passed"
        assert rb["errors"]

        dd = tmp_path / f"dn_{idx}"
        dd.mkdir()
        hdr_d, man_d, spec_d = _copy_fixture(dd)
        bad_dn = f"Starts at revision 1; {phrase} draft."
        h_d = hdr_d.read_text(encoding="utf-8")
        assert old_dn in h_d
        hdr_d.write_text(h_d.replace(old_dn, bad_dn, 1), encoding="utf-8")
        m_d = json.loads(man_d.read_text(encoding="utf-8"))
        for entry in m_d["bitfields_and_constants"]:
            if entry["symbol"] == "UNCP_W1_DVSEC_REV":
                entry["design_note"] = bad_dn
        man_d.write_text(json.dumps(m_d, indent=2) + "\n", encoding="utf-8")
        pd, rd = verify(hdr_d, man_d, spec_d)
        assert not pd, f"Design note {phrase!r} unexpectedly passed"
        assert rd["errors"]


def test_attempt19_reversed_legacy_magics_and_global_legacy_ids_fail(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 19: reversed legacy v0.3 magics and legacy IDs/versions fail on any constant."""
    old_macro = "#define UNCP_W1_DVSEC_REV                   1U"
    bad_vals = (
        ("0x55435047U", "0x55435047"),
        ("0x554B5650U", "0x554B5650"),
        ("0x55435043U", "0x55435043"),
        ("0x55435052U", "0x55435052"),
        ("0x554EU", "0x554E"),
        ("0x00000300U", "0x00000300"),
    )
    for idx, (c_lit, spec_lit) in enumerate(bad_vals):
        d = tmp_path / f"val_{idx}"
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        h_text = hdr.read_text(encoding="utf-8")
        assert old_macro in h_text
        hdr.write_text(
            h_text.replace(
                old_macro,
                f"#define UNCP_W1_DVSEC_REV                   {c_lit}",
                1,
            ),
            encoding="utf-8",
        )
        m_data = json.loads(man.read_text(encoding="utf-8"))
        for entry in m_data["bitfields_and_constants"]:
            if entry["symbol"] == "UNCP_W1_DVSEC_REV":
                entry["value"] = c_lit
        man.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")
        s_text = spec.read_text(encoding="utf-8")
        assert "`UNCP_W1_DVSEC_REV = 1U`" in s_text
        spec.write_text(
            s_text.replace(
                "`UNCP_W1_DVSEC_REV = 1U`",
                f"`UNCP_W1_DVSEC_REV = {spec_lit}U`",
            ),
            encoding="utf-8",
        )
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Legacy value {c_lit} unexpectedly passed on UNCP_W1_DVSEC_REV"
        assert len(report["errors"]) == 1, report["errors"]
        assert "Anti-cribbing violation" in report["errors"][0], report["errors"]


def test_attempt20_linear_time_and_no_recursion_error_on_nested_links() -> None:
    """Gate 2 attempt 20: iterative bracket stack avoids O(2^n) blowup and RecursionError."""
    for payload in (
        "[" * 200 + "a" + "](x)" * 200,
        "![" * 1200 + "a" + "](x)" * 1200,
        "[" * 5000 + "a",
    ):
        t0 = time.monotonic()
        result = _strip_inline_links_once(payload)
        elapsed = time.monotonic() - t0
        assert isinstance(result, str)
        assert elapsed < 0.5, f"Too slow ({elapsed:.3f}s) on payload len={len(payload)}"


def test_attempt20_html_tags_comments_and_autolinks_atomic_in_link_labels() -> None:
    """Gate 2 attempt 20: HTML tags, comments, and autolinks remain atomic inside link labels."""
    assert (
        _strip_inline_links_once('[a <span data-x="](z)">b</span>](u)')
        == 'a <span data-x="](z)">b</span>'
    )
    for sec in ("3.2", "3.10"):
        payloads = (
            f"### [x <span data-x='](u \"'>{sec}\")</span>](v)",
            f'### [x <!-- ](u " -->{sec}")](v)',
            f'### [x <https://a.example/](u+">{sec}")>](v)',
        )
        for p in payloads:
            assert _find_section_headings(p, sec), f"Missed {sec} heading: {p!r}"


def test_attempt20_bare_dest_32_paren_cap_and_code_span_in_strip_markdown_links() -> None:
    """Gate 2 attempt 20: bare dest enforces 32-paren cap and _strip_markdown_links skips code spans."""
    ok_32 = "[a](u" + "(" * 32 + "b" + ")" * 32 + ")"
    bad_33 = "[a](u" + "(" * 33 + "b" + ")" * 33 + ")"
    assert _strip_inline_links_once(ok_32) == "a"
    assert _strip_inline_links_once(bad_33) == bad_33
    assert _strip_markdown_links("`[3.2](x)`") == "`[3.2](x)`"
    assert _strip_markdown_links("`[3.2][ref]`") == "`[3.2][ref]`"


def test_attempt20_morphological_and_camelcase_provenance_contradictions_fail(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 20: plagiarism, recopied, copying, and copiedFrom fail verify()."""
    old_dn = "Starts at revision 1 for the DVSEC-based UNCP-W1 discovery layout."
    for idx, word in enumerate(("plagiarism", "recopied", "copying", "copiedFrom")):
        d = tmp_path / f"case_{idx}"
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        bad_dn = f"Starts at revision 1; {word} draft note."
        h_text = hdr.read_text(encoding="utf-8")
        assert old_dn in h_text
        hdr.write_text(h_text.replace(old_dn, bad_dn, 1), encoding="utf-8")
        m_data = json.loads(man.read_text(encoding="utf-8"))
        for entry in m_data["bitfields_and_constants"]:
            if entry["symbol"] == "UNCP_W1_DVSEC_REV":
                entry["design_note"] = bad_dn
        man.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Contradiction {word!r} unexpectedly passed"
        assert report["errors"]


def test_attempt20_negative_magic_and_c_octal_helpers() -> None:
    """Gate 2 attempt 20: negated forbidden magic and C11 octal/leading-zero helper parsing."""
    assert _contains_forbidden_magic(-0x454D564E)
    assert normalize_c_int("010") == 8
    assert normalize_c_int("08") is None
    assert normalize_c_int("0") == 0


def test_attempt20_parse_doc_tags_file_doc_cardinality() -> None:
    """Gate 2 attempt 20: parse_doc_tags enforces unique and present @file and SPDX lines."""
    dup_spdx = (
        "/**\n"
        " * @file uncp_abi.h\n"
        " * SPDX-License-Identifier: Apache-2.0 OR MIT\n"
        " * SPDX-License-Identifier: MIT\n"
        " * @brief Valid brief text here for testing.\n"
        " */"
    )
    _tags, errs_dup_spdx = parse_doc_tags(dup_spdx, is_file_doc=True)
    assert any("Duplicate 'SPDX-License-Identifier:'" in e for e in errs_dup_spdx), errs_dup_spdx

    dup_file = (
        "/**\n"
        " * @file uncp_abi.h\n"
        " * @file other.h\n"
        " * SPDX-License-Identifier: Apache-2.0 OR MIT\n"
        " * @brief Valid brief text here for testing.\n"
        " */"
    )
    _tags, errs_dup_file = parse_doc_tags(dup_file, is_file_doc=True)
    assert any("Duplicate '@file'" in e for e in errs_dup_file), errs_dup_file

    missing_both = "/**\n * @brief Valid brief text here for testing.\n */"
    _tags, errs_missing = parse_doc_tags(missing_both, is_file_doc=True)
    assert any("Missing required '@file'" in e for e in errs_missing), errs_missing
    assert any(
        "Missing required 'SPDX-License-Identifier:'" in e for e in errs_missing
    ), errs_missing


def test_attempt21_linear_scaling_unclosed_angle_atoms_and_distinct_backticks() -> None:
    """Gate 2 attempt 21: unclosed angle atoms and distinct backtick runs stay O(n)."""
    payloads = (
        "<!--" * 4000,
        "<?" * 4000,
        "<![CDATA[" * 4000,
        "<!--" * 4000 + ">",
        " ".join("`" * k for k in range(1, 201)),
    )
    for payload in payloads:
        t0 = time.monotonic()
        result = _strip_inline_links_once(payload)
        elapsed = time.monotonic() - t0
        assert result == payload
        assert elapsed < 0.1, f"Too slow ({elapsed:.4f}s) for payload len={len(payload)}"


def test_attempt21_explicit_null_pci_sig_reference_on_original_uncp_fails(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 21: explicit pci_sig_reference: null on ORIGINAL_UNCP entries fails."""
    for kind in ("file", "register", "constant", "struct", "field"):
        d = tmp_path / kind
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        m_data = json.loads(man.read_text(encoding="utf-8"))
        if kind == "file":
            m_data["files"][0]["pci_sig_reference"] = None
        elif kind == "register":
            m_data["registers"][0]["pci_sig_reference"] = None
        elif kind == "constant":
            target = next(
                e
                for e in m_data["bitfields_and_constants"]
                if e["origin"] == "ORIGINAL_UNCP"
            )
            target["pci_sig_reference"] = None
        elif kind == "struct":
            m_data["structs"][0]["pci_sig_reference"] = None
        else:
            target = next(
                f
                for s in m_data["structs"]
                for f in s["fields"]
                if f["origin"] == "ORIGINAL_UNCP"
            )
            target["pci_sig_reference"] = None
        man.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"explicit null pci_sig_reference on {kind} passed"
        assert any(
            "non-PCI_SIG_BASELINE entry must not define pci_sig_reference." in e
            for e in report["errors"]
        ), report["errors"]


def test_attempt21_parse_spec_section_3_10_enforces_9_structs_43_fields() -> None:
    """Gate 2 attempt 21: direct parse_spec_section_3_10 enforces 13 structs and 53 fields."""
    base_spec = REAL_SPEC.read_text(encoding="utf-8")
    target_line = (
        "| `struct uncp_w1_event_slot` (64B, 8) | `@0 state: uint32_t (4)`, "
        "`@4 event_kind: uint16_t (2)`, `@6 dropped_before: uint16_t (2)`, "
        "`@8 session_id: uint64_t (8)`, `@16 event_seq: uint64_t (8)`, "
        "`@24 timestamp_ns: uint64_t (8)`, `@32 arg0: uint64_t (8)`, "
        "`@40 arg1: uint64_t (8)`, `@48 arg2: uint64_t (8)`, "
        "`@56 arg3: uint64_t (8)` |"
    )
    assert target_line in base_spec
    spec_8 = base_spec.replace(target_line + "\n", "", 1)
    _c8, _b8, s8, errs_8 = parse_spec_section_3_10(spec_8)
    assert len(s8) == 12
    assert any("exactly 13 wire structures, found 12." in e for e in errs_8), errs_8
    assert any("exactly 53 fields total, found 43." in e for e in errs_8), errs_8

    extra_line = (
        "| `struct uncp_w1_fake` (8B, 8) | `@0 val: uint64_t (8)` |\n"
    )
    spec_10 = base_spec.replace(target_line + "\n", target_line + "\n" + extra_line, 1)
    _c10, _b10, s10, errs_10 = parse_spec_section_3_10(spec_10)
    assert len(s10) == 14
    assert any("exactly 13 wire structures, found 14." in e for e in errs_10), errs_10
    assert any("exactly 53 fields total, found 54." in e for e in errs_10), errs_10


def test_attempt21_ref_label_blank_line_rejected() -> None:
    """Gate 2 attempt 21: _parse_ref_label_tail rejects blank lines inside ref labels."""
    assert _parse_ref_label_tail("[b\n\nc]", 0) is None
    assert _parse_ref_label_tail("[b\n \nc]", 0) is None
    stripped = _strip_markdown_links("[a][b\n\nc]")
    assert "b\n\nc" in stripped


def test_attempt21_copy_copies_recopy_recopies_contradictions_fail(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 21: copy, copies, recopy, and recopies fail verify()."""
    old_dn = "Starts at revision 1 for the DVSEC-based UNCP-W1 discovery layout."
    phrases = (
        "Direct copy of NVMe CAP register map.",
        "Copies the NVMe register layout here.",
        "Recopy from legacy vendor datasheet.",
        "Recopies legacy layout.",
    )
    for idx, bad_dn in enumerate(phrases):
        d = tmp_path / f"copy_{idx}"
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        h_text = hdr.read_text(encoding="utf-8")
        assert old_dn in h_text
        hdr.write_text(h_text.replace(old_dn, bad_dn, 1), encoding="utf-8")
        m_data = json.loads(man.read_text(encoding="utf-8"))
        for entry in m_data["bitfields_and_constants"]:
            if entry["symbol"] == "UNCP_W1_DVSEC_REV":
                entry["design_note"] = bad_dn
        man.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Phrase {bad_dn!r} unexpectedly passed"
        assert any("contradictory provenance claim" in e for e in report["errors"]), report["errors"]


def test_attempt22_linear_time_interleaved_images_and_links() -> None:
    """Gate 2 attempt 22: interleaved unclosed image openers and non-image links stay O(n)."""
    for payload in (
        _strip_inline_links_once,
        _strip_markdown_links,
    ):
        text = "![" * 4000 + ("[](x)" if payload is _strip_inline_links_once else "[]") * 4000
        t0 = time.monotonic()
        result = payload(text)
        elapsed = time.monotonic() - t0
        assert isinstance(result, str)
        assert elapsed < 0.1, f"Too slow ({elapsed:.4f}s) on interleaved len={len(text)}"


def test_attempt22_provenance_article_and_hyphen_evasion_fail(tmp_path: Path) -> None:
    """Gate 2 attempt 22: article and internal-separator evasion variants fail verify()."""
    old_dn = "Starts at revision 1 for the DVSEC-based UNCP-W1 discovery layout."
    phrases = (
        "Starts at revision 1; not a clean room draft.",
        "Starts at revision 1; not a clean-room draft.",
        "Starts at revision 1; not_a_clean_room draft.",
        "Co-pied from commercial standard register layout.",
    )
    for idx, bad_dn in enumerate(phrases):
        d = tmp_path / f"evade_{idx}"
        d.mkdir()
        hdr, man, spec = _copy_fixture(d)
        h_text = hdr.read_text(encoding="utf-8")
        assert old_dn in h_text
        hdr.write_text(h_text.replace(old_dn, bad_dn, 1), encoding="utf-8")
        m_data = json.loads(man.read_text(encoding="utf-8"))
        for entry in m_data["bitfields_and_constants"]:
            if entry["symbol"] == "UNCP_W1_DVSEC_REV":
                entry["design_note"] = bad_dn
        man.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Evasion phrase {bad_dn!r} unexpectedly passed"
        assert any("contradictory provenance claim" in e for e in report["errors"]), report["errors"]


def test_attempt22_find_section_headings_glued_boundaries() -> None:
    """Gate 2 attempt 22: stripped link/HTML/code-span boundaries do not glue words onto 3.2."""
    cases = (
        "### [a[3.2](x)](y)",
        "### [foo](bar)3.2",
        "### foo[3.2](x)",
        "### [a](b)<!-->3.2",
        "### [a](b)<!--->3.2",
        "### [a](b)<!-- -- -->3.2",
        "### [a](b)<!DOCTYPE x>3.2",
        "### `a`[3.2](x)`b`",
    )
    for case in cases:
        assert _find_section_headings(case, "3.2"), f"Missed glued 3.2 heading: {case!r}"


def test_attempt22_direct_spec_parsers_semantic_validation_and_single_structure_check(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 22: direct §3.2/§3.10 semantic checks pass and verify() checks structure once."""
    base_spec = REAL_SPEC.read_text(encoding="utf-8")
    for mutated, needle in (
        (
            base_spec.replace(
                "`UNCP_W1_DVSEC_HDR1_REV_SHIFT = 16U` (`19:16`)",
                "`UNCP_W1_DVSEC_HDR1_REV_SHIFT = 16U`",
                1,
            ),
            "requires an inline bit range",
        ),
        (
            base_spec.replace("(`19:16`)", "(`16:19`)", 1),
            "invalid/out-of-bounds bit range",
        ),
        (
            base_spec.replace("(`19:16`)", "(`99:16`)", 1),
            "invalid/out-of-bounds bit range",
        ),
        (
            base_spec.replace(
                "`UNCP_W1_DVSEC_REV = 1U`, `UNCP_W1_DVSEC_LEN = 28U`",
                "`UNCP_W1_DVSEC_REV = 1U` (`0:0`), `UNCP_W1_DVSEC_LEN = 28U`",
            ),
            "must not declare inline bit range",
        ),
        (
            base_spec.replace(
                "| `struct uncp_w1_region_unreg_req` (8B, 8) |",
                "| `struct uncp_w1_region_unreg_req` (16B, 8) |",
                1,
            ),
            "field size sum 8 does not match declared size 16",
        ),
        (
            base_spec.replace(
                "`@8 byte_len: uint64_t (8)`",
                "`@16 byte_len: uint64_t (8)`",
                1,
            ),
            "does not match contiguous offset 8",
        ),
    ):
        assert mutated != base_spec
        _c, _b, _s, errs = parse_spec_section_3_10(mutated)
        assert any(needle in e for e in errs), f"Expected {needle!r} in {errs}"

    magic_row = (
        "| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` | 32 / RO | `0x31575055` | `ORIGINAL_UNCP` |"
    )
    assert magic_row in base_spec
    for bad_row, needle in (
        (
            "| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` | 64 / RO | `0x31575055` | `ORIGINAL_UNCP` |",
            "must have width 32 bits",
        ),
        (
            "| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` | 32 / RW | `0x31575055` | `ORIGINAL_UNCP` |",
            "access mismatch: got 'RW', expected 'RO'",
        ),
        (
            "| 1 | `0x0100` | `UNCP_W1_REG_MAGIC` | 32 / RO | `0x31575055` | `ORIGINAL_UNCP` |",
            "block mismatch",
        ),
        (
            "| 0 | `0x0000` | `UNCP_W1_REG_MAGIC` | 32 / RO | `0x31575055` | `ORIGINAL_UNCP` |",
            "invalid/reserved/unaligned offset",
        ),
        (
            "| 0 | `0x0101` | `UNCP_W1_REG_MAGIC` | 32 / RO | `0x31575055` | `ORIGINAL_UNCP` |",
            "invalid/reserved/unaligned offset",
        ),
    ):
        _rows, errs = parse_spec_register_table(base_spec.replace(magic_row, bad_row, 1))
        assert any(needle in e for e in errs), f"Expected {needle!r} in {errs}"

    hdr, man, spec = _copy_fixture(tmp_path)
    spec.write_text(base_spec + "\n<h4>Shadow</h4>\n", encoding="utf-8")
    passed, report = verify(hdr, man, spec)
    assert not passed
    html_errs = [
        e
        for e in report["errors"]
        if "forbidden raw HTML heading or non-rendered element tag" in e
    ]
    assert len(html_errs) == 1, f"Expected single structure error, got {html_errs}"


def test_attempt22_struct_close_brace_space_semicolon_no_cross_span(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 22: '} ;' closing delimiter does not cause orig_match to span across structs."""
    hdr, man, spec = _copy_fixture(tmp_path)
    h_text = hdr.read_text(encoding="utf-8")
    target = "    uint32_t window_offset;\n};"
    assert target in h_text
    hdr.write_text(
        h_text.replace(target, "    uint32_t window_offset;\n} ;", 1),
        encoding="utf-8",
    )
    passed, report = verify(hdr, man, spec)
    assert passed, report["errors"]

    d2 = tmp_path / "missing_slot_doc"
    d2.mkdir()
    hdr2, man2, spec2 = _copy_fixture(d2)
    h2 = hdr2.read_text(encoding="utf-8").replace(
        target, "    uint32_t window_offset;\n} ;", 1
    )
    slot_doc = (
        "    /**\n"
        "     * @brief Naturally aligned 32-bit atomic ownership publication word (FREE=0, REQUEST=1, RESPONSE=2).\n"
        "     * Origin: ORIGINAL_UNCP\n"
        "     * Design note: Placed at offset 0 for direct 32-bit atomic release/acquire synchronization between host and device.\n"
        "     * Non-copying confirmation: Confirmed not copied from any commercial standard.\n"
        "     */\n"
    )
    assert slot_doc in h2
    hdr2.write_text(h2.replace(slot_doc, "", 1), encoding="utf-8")
    passed2, report2 = verify(hdr2, man2, spec2)
    assert not passed2
    assert any("uncp_w1_slot" in e for e in report2["errors"]), report2["errors"]


def test_attempt23_register_access_three_way_binding_and_direct_table_check(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 23: RO/RW/WO access is bound across header @brief, manifest, and §3.2."""
    hdr, man, spec = _copy_fixture(tmp_path)
    m_data = json.loads(man.read_text(encoding="utf-8"))
    for reg in m_data["registers"]:
        if reg["symbol"] == "UNCP_W1_REG_PROTO_VERSION":
            reg["access"] = "RW"
        elif reg["symbol"] == "UNCP_W1_REG_HOST_POKE_SEQ":
            reg["access"] = "RO"
    man.write_text(json.dumps(m_data, indent=2) + "\n", encoding="utf-8")

    s_text = spec.read_text(encoding="utf-8")
    old_pv = "| 0 | `0x0104` | `UNCP_W1_REG_PROTO_VERSION` | 32 / RO | `0x00010000` | `ORIGINAL_UNCP` |"
    new_pv = "| 0 | `0x0104` | `UNCP_W1_REG_PROTO_VERSION` | 32 / RW | `0x00010000` | `ORIGINAL_UNCP` |"
    old_ps = "| 3 | `0x0400` | `UNCP_W1_REG_HOST_POKE_SEQ` | 32 / WO | N/A | `ORIGINAL_UNCP` |"
    new_ps = "| 3 | `0x0400` | `UNCP_W1_REG_HOST_POKE_SEQ` | 32 / RO | N/A | `ORIGINAL_UNCP` |"
    assert old_pv in s_text and old_ps in s_text
    s_mut = s_text.replace(old_pv, new_pv, 1).replace(old_ps, new_ps, 1)
    spec.write_text(s_mut, encoding="utf-8")

    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any(
        "UNCP_W1_REG_PROTO_VERSION: @brief access 'RO' mismatches manifest access 'RW'" in e
        for e in report["errors"]
    ), report["errors"]
    assert any(
        "UNCP_W1_REG_HOST_POKE_SEQ: @brief access 'WO' mismatches manifest access 'RO'" in e
        for e in report["errors"]
    ), report["errors"]
    assert any(
        "Spec §3.2 register UNCP_W1_REG_PROTO_VERSION access mismatch: got 'RW', expected 'RO'" in e
        for e in report["errors"]
    ), report["errors"]
    assert any(
        "Spec §3.2 register UNCP_W1_REG_HOST_POKE_SEQ access mismatch: got 'RO', expected 'WO'" in e
        for e in report["errors"]
    ), report["errors"]

    _rows, errs_direct = parse_spec_register_table(s_mut)
    assert any("UNCP_W1_REG_PROTO_VERSION access mismatch" in e for e in errs_direct), errs_direct
    assert any("UNCP_W1_REG_HOST_POKE_SEQ access mismatch" in e for e in errs_direct), errs_direct


def test_attempt23_direct_parse_spec_section_3_10_type_size_and_mask_shift_semantics() -> None:
    """Gate 2 attempt 23: direct parse_spec_section_3_10 validates type/size and mask/shift bit ranges."""
    base_spec = REAL_SPEC.read_text(encoding="utf-8")
    for mutated, needle in (
        (
            base_spec.replace(
                "`@4 format: uint16_t (2)`",
                "`@4 format: uint32_t (2)`",
                1,
            ),
            "type 'uint32_t' does not match declared size 2",
        ),
        (
            base_spec.replace(
                "`UNCP_W1_DVSEC_BAR_MASK = 0x00000007U` (`2:0`)",
                "`UNCP_W1_DVSEC_BAR_MASK = 0x00000007U` (`31:0`)",
                1,
            ),
            "does not match bit range '31:0'",
        ),
        (
            base_spec.replace(
                "`UNCP_W1_DVSEC_HDR1_REV_SHIFT = 16U` (`19:16`)",
                "`UNCP_W1_DVSEC_HDR1_REV_SHIFT = 16U` (`31:15`)",
                1,
            ),
            "does not match bit range lower bound '31:15'",
        ),
    ):
        assert mutated != base_spec
        _c, _b, _s, errs = parse_spec_section_3_10(mutated)
        assert any(needle in e for e in errs), f"Expected {needle!r} in {errs}"


def test_attempt24_empty_block_comment_slash_star_star_slash_flagged(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 24: empty closed block comment '/**/' is rejected and not merged into Doxygen."""
    comment_errs = find_inline_or_nondoc_comments("/**/\n/** doc */\n")
    assert any("Non-Doxygen block comment" in e for e in comment_errs), comment_errs

    stripped, doc_count, strip_errs = _strip_docstrings("/**/\n/** doc */\nint x;\n")
    assert strip_errs == [], strip_errs
    assert doc_count == 1, doc_count
    assert "/**/" in stripped, stripped

    hdr, man, spec = _copy_fixture(tmp_path)
    _inject_before_endif(hdr, "/**/")
    passed, report = verify(hdr, man, spec)
    assert not passed
    assert any("Non-Doxygen block comment" in e for e in report["errors"]), report["errors"]


def test_attempt24_code_spanned_html_delimiters_preserved_in_heading_scan() -> None:
    """Gate 2 attempt 24: code-spanned HTML delimiters do not erase section numbers in headings."""
    for sec in ("3.2", "3.10"):
        for heading in (
            f"### `<!--` {sec} `-->`",
            f"### `<script>` {sec} `</script>`",
            f"### `<style>` {sec} `</style>`",
            f"### `<iframe>` {sec} `</iframe>`",
            f"### `<template>` {sec} `</template>`",
            f"`<!--` {sec} `-->`\n===",
            f"### `<!-- {sec} -->`",
        ):
            found = _find_section_headings(heading, sec)
            assert len(found) == 1, f"Expected heading match for {heading!r}, got {found!r}"
        assert _find_section_headings(f"### <!-- {sec} -->", sec) == []
        assert _find_section_headings(f"### <script>{sec}</script>", sec) == []


def test_attempt24_parse_spec_register_table_rejects_duplicate_and_reserved_offsets() -> None:
    """Gate 2 attempt 24: direct parse_spec_register_table rejects duplicate and reserved offsets."""
    base_spec = REAL_SPEC.read_text(encoding="utf-8")
    orig_features = "| 0 | `0x0108` | `UNCP_W1_REG_FEATURES` | 32 / RO | Device-specific | `ORIGINAL_UNCP` |"
    assert orig_features in base_spec

    dup_spec = base_spec.replace(
        orig_features,
        "| 0 | `0x0104` | `UNCP_W1_REG_FEATURES` | 32 / RO | Device-specific | `ORIGINAL_UNCP` |",
        1,
    )
    _rows_dup, errs_dup = parse_spec_register_table(dup_spec, _validate_structure=False)
    assert any("duplicate offset" in e for e in errs_dup), errs_dup

    res_spec = base_spec.replace(
        orig_features,
        "| 0 | `0x0128` | `UNCP_W1_REG_FEATURES` | 32 / RO | Device-specific | `ORIGINAL_UNCP` |",
        1,
    )
    _rows_res, errs_res = parse_spec_register_table(res_spec, _validate_structure=False)
    assert any("reserved register range" in e for e in errs_res), errs_res


def test_attempt24_parse_spec_section_3_10_rejects_duplicate_struct_field_name() -> None:
    """Gate 2 attempt 24: direct parse_spec_section_3_10 rejects duplicate field names in a struct."""
    base_spec = REAL_SPEC.read_text(encoding="utf-8")
    orig_row = "| `struct uncp_w1_region_extent` (16B, 8) | `@0 dma_addr: uint64_t (8)`, `@8 byte_len: uint64_t (8)` |"
    dup_row = "| `struct uncp_w1_region_extent` (16B, 8) | `@0 dma_addr: uint64_t (8)`, `@8 dma_addr: uint64_t (8)` |"
    assert orig_row in base_spec
    _c, _b, _s, errs = parse_spec_section_3_10(
        base_spec.replace(orig_row, dup_row, 1),
        _validate_structure=False,
    )
    assert any("duplicate field name" in e for e in errs), errs


def test_attempt25_angle_atoms_with_backticks_preserve_heading_text() -> None:
    """Gate 2 attempt 25: angle atoms containing backticks do not swallow visible heading text."""
    for heading, sec in (
        ("### <!-- ` --> 3.2 <!-- ` -->", "3.2"),
        ("### <!-- ` --> [3.2](http://x) <!-- ` -->", "3.2"),
        ("### <!-- ` --> **3.2** <!-- ` -->", "3.2"),
        ("### <!-- ` --> 3.10 <!-- ` -->", "3.10"),
        ('### <a title="`"></a> 3.2 <a title="`"></a>', "3.2"),
    ):
        found = _find_section_headings(heading, sec)
        assert len(found) == 1, f"Expected match for {heading!r}, got {found!r}"


def test_attempt25_find_inline_or_nondoc_comments_linear_scaling() -> None:
    """Gate 2 attempt 25: find_inline_or_nondoc_comments scales linearly on repeated block markers."""
    for marker, expected_count in (("/**/", 8001), ("/*", 8000)):
        sample = marker * 8000
        start = time.perf_counter()
        errs = find_inline_or_nondoc_comments(sample)
        elapsed = time.perf_counter() - start
        assert len(errs) == expected_count, (
            f"Expected {expected_count} errors for {marker!r}, got {len(errs)}"
        )
        assert elapsed < 0.5, f"Non-linear scaling for {marker!r}: {elapsed:.3f}s"


def test_attempt25_nested_block_comment_opener_inside_doxygen_rejected() -> None:
    """Gate 2 attempt 25: nested '/*' and '/**' openers inside Doxygen comments are flagged."""
    sample = (
        "/**\n"
        " * @brief Valid brief text here.\n"
        " /* nested comment\n"
        " /** nested doc\n"
        " * Origin: ORIGINAL_UNCP\n"
        " */\n"
    )
    comment_errs = find_inline_or_nondoc_comments(sample)
    nested_errs = [e for e in comment_errs if "Nested block comment opener '/*'" in e]
    assert len(nested_errs) == 2, comment_errs

    _stripped, _doc_count, strip_errs = _strip_docstrings(sample)
    assert any("Nested block comment opener '/*'" in e for e in strip_errs), strip_errs


def test_attempt25_parse_doc_tags_rejects_interior_delimiters_blanks_and_bad_file_tags() -> None:
    """Gate 2 attempt 25: parse_doc_tags rejects interior delimiters, blank lines, bad @file, and empty SPDX."""
    interior_open = "/**\n * @brief Valid brief text here.\n /**\n * Origin: ORIGINAL_UNCP\n */"
    _t, errs_open = parse_doc_tags(interior_open)
    assert any("Nested/interior '/**'" in e for e in errs_open), errs_open

    interior_close = "/**\n * @brief Valid brief text here.\n */\n * Origin: ORIGINAL_UNCP\n */"
    _t, errs_close = parse_doc_tags(interior_close)
    assert any("Nested/interior '*/'" in e for e in errs_close), errs_close

    interior_blank = "/**\n * @brief Valid brief text here.\n\n * Origin: ORIGINAL_UNCP\n */"
    _t, errs_blank = parse_doc_tags(interior_blank)
    assert any("Blank line forbidden" in e for e in errs_blank), errs_blank

    bad_file = (
        "/**\n"
        " * @file wrong_name.h\n"
        " * SPDX-License-Identifier: Apache-2.0 OR MIT\n"
        " * @brief Valid brief text here.\n"
        " */"
    )
    _t, errs_file = parse_doc_tags(bad_file, is_file_doc=True)
    assert any("'@file' must be 'uncp_abi.h'" in e for e in errs_file), errs_file

    empty_spdx = (
        "/**\n"
        " * @file uncp_abi.h\n"
        " * SPDX-License-Identifier: \n"
        " * @brief Valid brief text here.\n"
        " */"
    )
    _t, errs_spdx = parse_doc_tags(empty_spdx, is_file_doc=True)
    assert any("'SPDX-License-Identifier:' must not be empty" in e for e in errs_spdx), errs_spdx


def test_attempt26_parse_spec_register_table_no_backslash_redos() -> None:
    """Gate 2 attempt 26: malformed §3.2 rows with backslash runs do not trigger exponential ReDoS."""
    base_spec = REAL_SPEC.read_text(encoding="utf-8")
    target = "| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` | 32 / RO | `0x31575055` | `ORIGINAL_UNCP` |"
    assert target in base_spec
    malformed = "| 0 | `0x0100` | `UNCP_W1_REG_MAGIC` | 32 / RO | " + ("\\" * 200)
    mutated = base_spec.replace(target, malformed, 1)
    start = time.perf_counter()
    _rows, errs = parse_spec_register_table(mutated, _validate_structure=False)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5, f"Exponential ReDoS detected: {elapsed:.3f}s"
    assert any("Unparsed or malformed table row" in e for e in errs), errs


def test_attempt26_find_section_headings_linear_whitespace_and_backticks() -> None:
    """Gate 2 attempt 26: _find_section_headings scales linearly on whitespace and backtick runs."""
    for sample in (
        "### a" + (" " * 16000) + "x\n",
        "### " + ("`" * 16000) + "\n",
    ):
        start = time.perf_counter()
        found = _find_section_headings(sample, "3.2")
        elapsed = time.perf_counter() - start
        assert elapsed < 0.5, f"Non-linear scaling detected: {elapsed:.3f}s"
        assert found == [], found
    spaced_dot = _find_section_headings("### 3 . 2 BAR0\n", "3.2")
    assert len(spaced_dot) == 1, spaced_dot


def test_attempt26_escaped_html_open_bracket_preserved_in_heading_scan() -> None:
    """Gate 2 attempt 26: CommonMark §2.4 backslash-escaped '<' is not treated as active HTML."""
    for sec in ("3.2", "3.10"):
        for heading in (
            f"### \\<script>{sec}</script>\n",
            f"### \\<!-- {sec} -->\n",
            f"### \\<style>{sec}</style>\n",
            f"### \\<iframe>{sec}</iframe>\n",
            f"### \\<template>{sec}</template>\n",
            f"### \\<?pi {sec} ?>\n",
            f"### \\<!DOCTYPE {sec}>\n",
        ):
            found = _find_section_headings(heading, sec)
            assert len(found) == 1, f"Expected match for {heading!r}, got {found!r}"
        assert _find_section_headings(f"### \\\\<script>{sec}</script>\n", sec) == []


def test_attempt27_strip_html_outside_code_spans_linear_prefix_selection() -> None:
    """Gate 2 attempt 27: placeholder-prefix collision handling runs in O(n) time."""
    for tail in ("`a`", r"\<"):
        sample = "\x00CS" + ("_" * 32000) + tail
        start = time.perf_counter()
        result = _strip_html_outside_code_spans(sample)
        elapsed = time.perf_counter() - start
        assert elapsed < 0.2, f"Non-linear prefix scan for {tail!r}: {elapsed:.3f}s"
        assert result.endswith(tail), f"Tail {tail!r} was corrupted: {result[-20:]!r}"


def test_attempt27_header_provenance_tags_reject_tab_u0009(tmp_path: Path) -> None:
    """Gate 2 attempt 27: U+0009 tabs in header provenance tags fail full verify()."""
    cases = (
        (" * Origin: ORIGINAL_UNCP", " * Origin:\tORIGINAL_UNCP"),
        (
            " * Design note: Ground-up session-and-slot",
            " * Design note: Ground-up\tsession-and-slot",
        ),
        (
            " * Non-copying confirmation: Confirmed not copied",
            " * Non-copying confirmation: Confirmed\tnot copied",
        ),
        (
            " * PCI-SIG reference: PCI Code and ID Assignment",
            " * PCI-SIG reference: PCI\tCode and ID Assignment",
        ),
    )
    for idx, (orig, mutated) in enumerate(cases):
        case_dir = tmp_path / f"tab_{idx}"
        case_dir.mkdir()
        hdr, man, spec = _copy_fixture(case_dir)
        text = hdr.read_text(encoding="utf-8")
        assert orig in text, f"Missing target {orig!r}"
        hdr.write_text(text.replace(orig, mutated, 1), encoding="utf-8")
        passed, report = verify(hdr, man, spec)
        assert not passed, f"Expected failure for {mutated!r}"
        assert any("U+0009" in e for e in report["errors"]), report["errors"]


def test_attempt27_parse_doc_tags_rejects_non_c11_line_separators() -> None:
    """Gate 2 attempt 27: parse_doc_tags rejects non-C11 control and Unicode line separators."""
    for sep in ("\x0b", "\x0c", "\x1c", "\x85", "\u2028", "\u2029"):
        code = f"U+{ord(sep):04X}"
        in_brief = (
            f"/**\n * @brief Valid brief description for test{sep}"
            " * Origin: ORIGINAL_UNCP\n */"
        )
        _t, errs_brief = parse_doc_tags(in_brief)
        assert errs_brief, f"Expected error for {code} in @brief"
        assert any(
            code in e or "printable ASCII" in e for e in errs_brief
        ), errs_brief

        in_origin = (
            "/**\n * @brief Valid brief description for test\n"
            f" * Origin: ORIGINAL_UNCP{sep} * Design note: Enough words here for note check.\n */"
        )
        _t, errs_origin = parse_doc_tags(in_origin)
        assert errs_origin, f"Expected error for {code} after Origin:"
        assert any(
            code in e or "printable" in e.lower() for e in errs_origin
        ), errs_origin


def test_attempt28_strip_container_prefixes_linear_scaling() -> None:
    """Gate 2 attempt 28: _strip_container_prefixes runs in O(n) time on repeated prefixes."""
    for prefix in ("> ", "1. "):
        sample = (prefix * 32000) + "### 3.2"
        start = time.perf_counter()
        result = _strip_container_prefixes(sample)
        elapsed = time.perf_counter() - start
        assert result == "### 3.2", repr(result[:40])
        assert elapsed < 0.2, f"Non-linear scaling for {prefix!r}: {elapsed:.3f}s"


def test_attempt28_no_double_html_unescape_or_code_span_unescape() -> None:
    """Gate 2 attempt 28: heading normalization decodes HTML entities once and skips code spans."""
    assert _normalize_heading_text("3&#38;#46;2", strip_shortcuts=False) == "3&#46;2"
    assert _normalize_heading_text("3&amp;#46;2", strip_shortcuts=False) == "3&#46;2"
    assert (
        _normalize_heading_text("3&#38;#38;#46;2", strip_shortcuts=True) == "3&#38;#46;2"
    )
    assert _find_section_headings("### `3&#46;2`\n", "3.2") == []
    assert len(_find_section_headings("### 3&#46;2\n", "3.2")) == 1


def test_attempt28_strip_docstrings_preserves_bare_cr_line_count() -> None:
    """Gate 2 attempt 28: _strip_docstrings preserves bare-CR line counts for parse_header()."""
    sample = "/**\r * @brief A\r */\r#ifndef UNCP_ABI_H\r"
    stripped, _doc_count, errs = _strip_docstrings(sample)
    assert errs == [], errs
    assert len(stripped.splitlines(keepends=True)) == 4

    cr_header = REAL_HEADER.read_text(encoding="utf-8").replace("\n", "\r")
    *_, parse_errs = parse_header(cr_header)
    assert not any("Internal parser invariant violated" in e for e in parse_errs), (
        parse_errs
    )


def test_attempt28_run_c11_probe_handles_quotes_in_header_filename(
    tmp_path: Path,
) -> None:
    """Gate 2 attempt 28: run_c11_probe stages header under a safe filename when path has quotes."""
    hdr = tmp_path / 'a"b.h'
    man = tmp_path / "uncp-abi-provenance.json"
    spec = tmp_path / "uncp-v1.0.md"
    shutil.copy2(REAL_HEADER, hdr)
    shutil.copy2(REAL_MANIFEST, man)
    shutil.copy2(REAL_SPEC, spec)
    passed, report = verify(hdr, man, spec)
    assert passed is True, report["errors"]
    assert report["errors"] == [], report["errors"]


def test_attempt29_find_section_headings_setext_linear_and_no_merge() -> None:
    """Gate 2 attempt 29: Setext backward scan stops at prior Setext underlines in O(n) time."""
    sample = "a\n---\n" * 2000
    start = time.perf_counter()
    assert _find_section_headings(sample, "3.2") == []
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5, f"Non-linear Setext scaling: {elapsed:.3f}s"
    assert _find_section_headings("3.2 Fake\n---\nSecond\n---\nThird\n---\n", "3.2") == [
        "3.2 Fake"
    ]


def test_attempt29_parse_doc_tags_rejects_edge_whitespace_and_embedded_delimiters() -> None:
    """Gate 2 attempt 29: parse_doc_tags checks raw printable ASCII and embedded comment delimiters."""
    for ch in ("\x0b", "\t", "\u00a0", "\u2029"):
        code = f"U+{ord(ch):04X}"
        _t, errs_trail = parse_doc_tags(
            f"/**\n * @brief Valid brief description text{ch}\n */"
        )
        assert any(code in e for e in errs_trail), errs_trail
    _t, errs_lead = parse_doc_tags(
        "/**\n\x0b * @brief Valid brief description text\n */"
    )
    assert any("U+000B" in e for e in errs_lead), errs_lead

    _t, errs_open = parse_doc_tags(
        "/**\n * @brief Valid brief description /** nested comment text\n */"
    )
    assert any("Nested/interior '/**'" in e for e in errs_open), errs_open

    _t, errs_close = parse_doc_tags(
        "/**\n * @brief Valid brief description */ nested\n */"
    )
    assert any("Nested/interior '*/'" in e for e in errs_close), errs_close


def test_attempt29_find_inline_or_nondoc_comments_bare_cr_line_numbers() -> None:
    """Gate 2 attempt 29: block-comment line numbers match C11 bare-CR line breaks."""
    for sample in ("a\rb\r/* bad */", "a\rb\r/** bad", "a\rb\r/** x /* y */"):
        errs = find_inline_or_nondoc_comments(sample)
        assert any("line 3" in e for e in errs), f"Expected line 3 for {sample!r}, got {errs}"


def test_attempt29_parse_header_c11_line_count_invariant_with_non_c11_separators() -> None:
    """Gate 2 attempt 29: _strip_docstrings and parse_header share C11 line-ending splitting."""
    sample = "/**\n * @file uncp_abi.h\x0b */\n#ifndef UNCP_ABI_H\n#define UNCP_ABI_H\n#endif\n"
    *_, parse_errs = parse_header(sample)
    assert not any("Internal parser invariant violated" in e for e in parse_errs), (
        parse_errs
    )
