# Project-relative stage receipts

Preprocessing, training and inference establish reuse baselines with the `sequifier.stage-receipt/v2` format. A receipt records the authored request, effective settings, producer version and filesystem observations. Its relative paths resolve against the active project root. Earlier receipts do not establish ownership or exact recovery for this release.

Use `--strict` to detect metadata changes at stable paths. Preserve file modification times for strict reuse across a copy. Use `--apply-new-defaults` to adopt numerical defaults that changed after publication.

Portable models and run checkpoints use version 102. Backbone manifests use version 101. Their readers require the current version. The checkpoint envelope owns the phase boundary and native recovery state. Metric tables use fixed headers and retain run IDs and committed byte offsets. Sequence publications write their manifest after their named shards. Initialization seeds, collection seeds and token codes retain their numerical algorithms.
