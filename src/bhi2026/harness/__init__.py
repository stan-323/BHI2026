"""Vendored IOTJ Experiment_results harness.

Only change vs upstream: sim.py gains an optional `decision_coeff_transform` hook in
run_method/run_suite (applied right after decision_coeff is built, before solve_slot_lp).
Identity transform reproduces baseline byte-for-byte — see tests/test_harness_patch.py.
"""
