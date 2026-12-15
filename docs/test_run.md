# Integration test run

Run from the project root with `python -m src.verify`.
The suite uses the fitted models, generated orders and real MiniLM encoder.
The API evidence check reads the nine HTTP exchanges from the separate localhost run.

~~~text
test_agent_policy_replay_uses_first_retrieved_source (test_copilot.Care.test_agent_policy_replay_uses_first_retrieved_source) ... ok
test_boundaries_and_errors (test_copilot.Care.test_boundaries_and_errors) ... ok
test_fresh_sessions (test_copilot.Care.test_fresh_sessions) ... ok
test_late_delivery_refund_and_eta_followups (test_copilot.Care.test_late_delivery_refund_and_eta_followups) ... ok
test_log_evidence (test_copilot.Care.test_log_evidence) ... ok
test_multiple_orders_and_follow_up (test_copilot.Care.test_multiple_orders_and_follow_up) ... ok
test_no_unrelated_order_carryover (test_copilot.Care.test_no_unrelated_order_carryover) ... ok
test_payment_wait_is_not_a_delivery_delay (test_copilot.Care.test_payment_wait_is_not_a_delivery_delay) ... ok
test_policy_question_with_explicit_id (test_copilot.Care.test_policy_question_with_explicit_id) ... ok
test_rejected_requests_do_not_replace_verified_facts (test_copilot.Care.test_rejected_requests_do_not_replace_verified_facts) ... ok
test_request_validation (test_copilot.Care.test_request_validation) ... ok
test_scripted_memory (test_copilot.Care.test_scripted_memory) ... ok
test_session_isolation (test_copilot.Care.test_session_isolation) ... ok
test_clean_tickets (test_copilot.Language.test_clean_tickets) ... ok
test_prompt (test_copilot.Language.test_prompt) ... ok
test_queue (test_copilot.Language.test_queue) ... ok
test_scope (test_copilot.Language.test_scope) ... ok
test_store (test_copilot.Language.test_store) ... ok
test_term_weight (test_copilot.Language.test_term_weight) ... ok
test_audit_and_cleaning (test_copilot.Orders.test_audit_and_cleaning) ... ok
test_champion_and_threshold (test_copilot.Orders.test_champion_and_threshold) ... ok
test_explanation_and_label_exclusion (test_copilot.Orders.test_explanation_and_label_exclusion) ... ok
test_monitor_windows_and_recovery (test_copilot.Orders.test_monitor_windows_and_recovery) ... ok
test_new_customer (test_copilot.Orders.test_new_customer) ... ok
test_prediction_parity (test_copilot.Orders.test_prediction_parity) ... ok
test_reweighting_removes_training_cell_association (test_copilot.Orders.test_reweighting_removes_training_cell_association) ... ok
test_service_feature_boundaries (test_copilot.Orders.test_service_feature_boundaries) ... ok
test_v2_scaling_uses_only_training_orders (test_copilot.Orders.test_v2_scaling_uses_only_training_orders) ... ok

----------------------------------------------------------------------
Ran 28 tests in 2.945s

OK
~~~
