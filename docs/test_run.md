# Integration test run

Run from the project root with `python -m src.verify`.
The suite uses the fitted models, generated orders and real MiniLM encoder.
The API evidence check reads the nine HTTP exchanges from the separate localhost run.

~~~text
test_boundaries_and_errors (test_copilot.Care.test_boundaries_and_errors) ... ok
test_fresh_sessions (test_copilot.Care.test_fresh_sessions) ... ok
test_log_evidence (test_copilot.Care.test_log_evidence) ... ok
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
test_new_customer (test_copilot.Orders.test_new_customer) ... ok
test_prediction_parity (test_copilot.Orders.test_prediction_parity) ... ok

----------------------------------------------------------------------
Ran 16 tests in 1.842s

OK
~~~
