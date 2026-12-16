"""Attach a policy task to a resolved model without rebuilding its interface."""

from sequifier.config.policy_config import (
    PolicyBinding,
    ResolvedPolicyBinding,
    is_reserved_action_label,
)
from sequifier.config.policy_inputs import observation_columns
from sequifier.io.categorical import inverse_id_map
from sequifier.model.execution_schema import ExecutionSchema
from sequifier.special_tokens import SPECIAL_TOKEN_ID_VALUES


def _action_labels(interface, name):
    support = [
        token
        for token in interface.target_decoder_ids[name]
        if token not in SPECIAL_TOKEN_ID_VALUES
    ]
    mapping = interface.id_maps.get(name)
    if mapping is None:
        return support
    labels = inverse_id_map(
        {
            label: token
            for label, token in mapping.items()
            if not is_reserved_action_label(label)
        },
        interface.categorical_label_types.get(name),
    )
    return [labels[token] for token in support if token in labels]


def resolve_action_ids(interface, name, field):
    """Resolve physical labels through the fitted codec, or raw IDs without a codec."""
    mapping = interface.id_maps.get(name)
    if mapping is not None:
        field.validate_label_type(name, interface)
    support = set(interface.target_decoder_ids[name])
    ids = []
    for label in field.values:
        if mapping is not None:
            token = interface.label_id(name, label)
            if token is None:
                raise ValueError(
                    f"{name}: action label {label!r} is absent from the model codec"
                )
        else:
            token = label
        if not isinstance(token, int) or token not in support:
            raise ValueError(f"{name}: action is absent from decoder support")
        if token in SPECIAL_TOKEN_ID_VALUES:
            raise ValueError(f"{name}: reserved tokens cannot be policy actions")
        ids.append(token)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(
            f"{name}: categorical actions need distinct executable decoder IDs"
        )
    return ids


def bind_policy(execution, interface_name, binding=None) -> ResolvedPolicyBinding:
    """Compile the task once and keep its portable declaration on the interface."""
    interface = execution.interface(interface_name)
    if binding is None:
        binding = interface.policy
    if binding is None:
        raise ValueError(f"Model interface {interface_name!r} has no policy alignment")
    if interface.tokens_per_item > 1 and interface.window_view.objective == "bert":
        raise ValueError(
            "Horizontal policy actions require a next-item interface. "
            "BERT predicts groups at the observed item."
        )
    schema = ExecutionSchema.from_interface(interface, execution.options.context_length)
    if (
        -binding.decision_position
        > execution.options.context_length - interface.decoder.support_length + 1
    ):
        raise ValueError("decision_position lies outside the source decoder output")
    values = {name: getattr(binding, name) for name in PolicyBinding.model_fields}
    storage = execution.interface_storage[interface_name]
    actions = dict(binding.actions)
    for name, field in actions.items():
        if name not in interface.target_columns:
            raise ValueError(f"{name}: policy action is not a model target")
        if name in interface.static_target_columns:
            raise ValueError(f"{name}: static_readout targets cannot be policy actions")
        if field.scale == "model" and name not in interface.prediction_distributions:
            raise ValueError(
                f"{name}: scale: model requires a model prediction_distributions entry"
            )
        if field.type != interface.target_column_types[name]:
            raise ValueError(f"{name}: action type differs from the model")
        if field.type == "categorical" and not field.values:
            labels = _action_labels(interface, name)
            if not labels:
                raise ValueError(f"{name}: no action labels are in decoder support")
            actions[name] = type(field).model_validate(
                {
                    **field.model_dump(),
                    "values": labels,
                }
            )
        if field.type == "categorical":
            resolve_action_ids(interface, name, actions[name])
    static = [
        item.key
        for item in schema.inputs
        if item.role == "static_feature" or item.key == "__preconditioning_image"
    ]
    temporal = [
        item.key
        for item in schema.inputs
        if item.key not in static and item.key != "attention_valid_mask"
    ]
    if binding.return_conditioned and "__policy_return" not in temporal:
        raise ValueError(
            "return conditioning requires an explicit __policy_return model input"
        )
    values.update(
        transforms=interface,
        raw_inputs=storage,
        observation_columns=observation_columns(temporal, binding),
        static_columns=static,
        actions=actions,
        action_order=[name for name in interface.target_columns if name in actions],
        input_schema=schema,
        context_length=execution.options.context_length,
        interface_name=interface_name,
    )
    for column, action in binding.previous_action_inputs.items():
        if column not in temporal:
            raise ValueError(f"{column}: previous action binding is not a model input")
        if (column in interface.categorical_columns) != (
            actions[action].type == "categorical"
        ):
            raise ValueError(f"{column}: feedback type differs from action {action!r}")
        actions[action].validate_label_type(column, interface)
    resolved = ResolvedPolicyBinding.model_validate(values)
    interface.policy = resolved.task_binding
    return resolved


def attachment_report(actor, original_parameters):
    policy = actor.config
    return {
        "mode": "adapt"
        if policy.previous_action_inputs
        or any(
            field.lower is not None or field.upper is not None
            for field in policy.actions.values()
        )
        or any(
            field.type == "categorical"
            and set(actor.action_decoder_ids(name))
            != set(actor.interface.target_decoder_ids[name])
            for name, field in policy.actions.items()
        )
        else "attach",
        "interface": actor.interface_name,
        "reused_parameters": [
            name
            for name, _ in actor.network.named_parameters()
            if name in original_parameters
        ],
        "new_parameters": [
            name
            for name, _ in actor.network.named_parameters()
            if name not in original_parameters
        ],
        "source_preprocessing": "preserved",
        "action_support": {
            name: field.model_dump(mode="json")
            for name, field in policy.actions.items()
        },
    }
