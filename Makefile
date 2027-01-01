.PHONY: verify-provenance test-provenance test-reference-model check-header check test-sims

verify-provenance:
	uv run scripts/verify_wire_provenance.py

test-provenance:
	uv run pytest -p no:cacheprovider tests/test_wire_v1_provenance.py -v

test-reference-model:
	uv run pytest -p no:cacheprovider tests/test_uncp_w1_reference_model.py -v

check-header:
	gcc -x c -std=c11 -Wall -Wextra -Werror -Wpedantic -fsyntax-only include/uncp_abi.h
	@out=$$(gcc -x c -std=c11 -U__BYTE_ORDER__ -D__BYTE_ORDER__=4321 -D__ORDER_LITTLE_ENDIAN__=1234 -fsyntax-only include/uncp_abi.h 2>&1); rc=$$?; test $$rc -ne 0 && printf '%s\n' "$$out" | grep -q 'UNCP-W1 wire structs require little-endian byte order'
	@out=$$(gcc -x c -std=c11 -U__BYTE_ORDER__ -fsyntax-only include/uncp_abi.h 2>&1); rc=$$?; test $$rc -ne 0 && printf '%s\n' "$$out" | grep -q 'UNCP-W1 requires compiler byte-order macros'

check: verify-provenance check-header test-provenance test-reference-model

test-sims:
	uv run pytest -p no:cacheprovider tests/test_sim*.py tests/test_physics_and_calibration.py tests/test_unified_*.py -v
