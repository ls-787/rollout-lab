# Compatibility and changes

## 0.2.0

All ten independent commands run on Python 3.9 or later and include a packaged `--demo`. CI checks 3.9, 3.11 and 3.14. Optional reference environments use Python 3.13. The [trainer exporters](INTEGRATION.md) use private or version-specific APIs with narrow compatibility.

- Added verified offline input from TRL 1.20.0 and the standard verl outcome estimator at bb7ae42. The strict importer requires explicit event IDs, complete groups and the final token mask. The original standalone Grposcope CLI still supports deliberate what-if inputs.
- Grposcope reports raw length, truncation and recorded coefficients per response. Its SD offset is configurable. Two historical experiments group by complete opening messages within the step and report this assumption.
- Klpilot preserves small residuals under large user-selected caps when removing an outlier. Previous versions could change direction because of cancellation.
- Policyclock accepts a bound on outstanding work. Groupquota can test planned budgets against future rounds. Rewardmixer separates sole-winner switches and tie changes.
- The walkthrough prints a compact comparison. Use `--json` for the original object. Documentation adds reward failure fixtures and a replay with a late conflicting score.

## 0.1.0

Initial ten commands for auditing online RL data and replaying changes to scheduling, scoring, control and return estimation. [Install a fixed revision](INSTALL.md).
