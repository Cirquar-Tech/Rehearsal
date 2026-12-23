## Summary

Describe the change and how it affects Rehearsal components or the toy example.

## Validation

- [ ] Ruff passes.
- [ ] `scripts/run_affected_tests.sh` passes, and the full
      `-m "not ray"` suite passes for a cross-cutting change.
- [ ] Documentation is updated.
- [ ] GPU/runtime validation is reported accurately or explicitly deferred.
- [ ] No global Ray or process cleanup was introduced.
