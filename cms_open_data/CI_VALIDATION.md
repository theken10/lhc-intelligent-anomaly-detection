# CI validation

The GitHub Actions workflow installs NumPy, pandas, scikit-learn and pytest, then runs the offline unit tests in `tests/`.

The automated tests cover deterministic generation of controlled feature perturbations and the rule that event/run identifiers are metadata, not model input features. They do not require the CERN ROOT dataset.

A separate local test run during implementation completed with 2 passing tests. The ROOT ingestion smoke test still needs to be run against a downloaded CMS Open Data file; no real-data processing result is claimed yet.
