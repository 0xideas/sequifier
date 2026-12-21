import json
from typing import Any

from sequifier.model.execution import ModelExecution
from sequifier.model.execution_schema import ExecutionSchema
from sequifier.typechecking import beartype


@beartype
def model_execution_config(config: Any) -> dict[str, Any]:
    """Serialize the execution contract and its fitted preprocessing metadata."""

    execution = ModelExecution.from_config(config)
    spec = execution.options
    interfaces = {}
    for name, interface in execution.interfaces.items():
        values = interface.model_dump(
            mode="python",
            exclude={
                "name": True,
                "window_view": True,
                "policy": True,
                "image_sources": {"__all__": {"path"}},
                "preconditioning_image": {"paths"},
            },
        )
        if prefix := interface.preconditioning_image:
            values["preconditioning_image"]["view_names"] = sorted(prefix.views)
        values["execution_schema"] = ExecutionSchema.from_interface(
            interface, spec.context_length, decoder_dtype=spec.decoder_dtype
        ).to_dict()
        values["depth_layouts"] = interface.depth_layouts.model_dump(mode="json")
        values.update(execution.interface_storage[name].model_dump(mode="python"))
        interfaces[name] = values
        if interface.policy is not None:
            values["policy"] = interface.policy.model_dump(mode="json")
    return {
        "training_objective": spec.training_objective,
        "forward_attention": spec.attention,
        "max_concat_tensors": spec.max_concat_tensors,
        "context_length": spec.context_length,
        "target_offset": spec.target_offset,
        "backbone": execution.backbone.model_dump(
            mode="python",
            exclude={"repository"},
        ),
        "embedding_layer_names": list(execution.embedding_layer_names),
        "layer_type_dtypes": spec.layer_type_dtypes,
        "interfaces": interfaces,
    }


def onnx_model_config(contract, name):
    """Serialize a single interface without converting categorical labels to strings."""
    interface = contract["interfaces"][name]
    maps = {
        column: list(mapping.items())
        for column, mapping in interface["id_maps"].items()
    }
    return json.dumps(
        {**contract, "interfaces": {name: {**interface, "id_maps": maps}}}
    )
