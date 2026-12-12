"""Current versions scoped to individual Sequifier contracts."""


class ContractVersions:
    # Checkpoint envelope and runner-owned payloads.
    RUN_CHECKPOINT = 102

    # Portable artifacts and training telemetry.
    MODEL_ARTIFACT = 100
    BACKBONE_MANIFEST = 100

    # Dataset storage and preprocessing resume records.
    PT_TENSOR_BATCH = 100
    DATASET_TENSOR_METADATA = 100
    DEPTH_TENSOR_METADATA = 100
    INDEXED_SEQUENCES = 102
    VIDEO_FRAME_INDEX = 100

    # Rollout records and offline source manifests.
    SEQUENCE_DATA_MANIFEST = 100

    FORECAST_ROLLOUT_ADAPTER = 100
    ONLINE_POLICY_ADAPTER = 100
    MODEL_EXECUTION_SCHEMA = 100
    POLICY_ONNX = 100

    # Simulator adapter protocol.
    CATEGORICAL_CONTROL = 100

    # External ONNX operator set.
    ONNX_OPSET = 18


FORECAST_ROLLOUT_PROTOCOL = "sequifier.forecast-rollout-adapter"
ONLINE_POLICY_PROTOCOL = "sequifier.online-policy-adapter"


def require_contract_version(contract: str, actual, expected: int) -> None:
    if not isinstance(actual, int) or isinstance(actual, bool) or actual != expected:
        raise ValueError(f"Unsupported {contract} version")
