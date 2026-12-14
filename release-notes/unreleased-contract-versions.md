# Project-relative stage receipts

Training uses `sequifier.stage-receipt/v4` for its run manifest. Preprocessing and inference use `sequifier.stage-receipt/v3`. A receipt records the authored request, effective settings, producer version and filesystem observations. Its relative paths resolve against the active project root. Earlier receipts do not establish ownership or exact recovery for this release.

Use `--strict` to detect metadata changes at stable paths. Preserve file modification times for strict reuse across a copy. Use `--apply-new-defaults` to adopt numerical defaults that changed after publication.

Portable models and backbone manifests use version 100. Run checkpoints use version 102. Their readers require the current version. Mixed-run checkpoints embed the active runner's checkpoint and record its committed phase boundary. Metric tables use fixed headers and retain run IDs and committed byte offsets. Sequence publications write their manifest after their named shards. Initialization seeds, collection seeds and token codes retain their numerical algorithms.
