import keyword

from sequifier.typechecking import beartype

CHECKPOINT_INVENTORIES = frozenset({"dependencies", "data_identity"})


@beartype
def identifier(value: str, usage: str) -> str:
    if "." in value or not value.isidentifier() or keyword.iskeyword(value):
        raise ValueError(
            f"{usage} {value!r} must be a valid identifier and cannot contain '.'."
        )
    return value


@beartype
def dataset_identifier(value: str, usage: str) -> str:
    """Dataset and view names occur as dictionary keys in checkpoint recovery."""
    if value in CHECKPOINT_INVENTORIES or value == "deferred_dependencies":
        raise ValueError(f"{usage} {value!r} is reserved for checkpoint inventories")
    return identifier(value, usage)


@beartype
def validate_module_dict_key(key: str, usage: str) -> None:
    if not key:
        raise ValueError(f"{usage} cannot be empty")
    if "." in key:
        raise ValueError(f"{usage} cannot contain '.'")

    from torch import nn

    try:
        nn.ModuleDict().add_module(key, None)
    except KeyError as error:
        raise ValueError(f"{usage} collides with a ModuleDict attribute") from error
