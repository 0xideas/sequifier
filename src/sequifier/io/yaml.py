import numpy
import yaml
from pydantic import BaseModel

from sequifier.helpers import ModelWindowView, StoredWindowLayout
from sequifier.typechecking import beartype


@beartype
def represent_sequifier_object(dumper, data):
    """Represent sequifier config objects as plain YAML mappings."""
    values = data.model_dump() if isinstance(data, BaseModel) else vars(data).copy()
    return dumper.represent_dict(values)


@beartype
def represent_numpy_float(dumper, data):
    """Represent NumPy floats as YAML floats."""
    return dumper.represent_float(float(data))


@beartype
def represent_numpy_int(dumper, data):
    """Represent NumPy integers as YAML integers."""
    return dumper.represent_int(int(data))


class TrainModelDumper(yaml.Dumper):
    """YAML dumper for sequifier config objects."""

    @beartype
    def increase_indent(self, flow=False, indentless=False):
        """Indent block sequences."""
        return super(TrainModelDumper, self).increase_indent(flow, False)


TrainModelDumper.add_representer(tuple, yaml.representer.SafeRepresenter.represent_list)
TrainModelDumper.add_representer(StoredWindowLayout, represent_sequifier_object)
TrainModelDumper.add_representer(ModelWindowView, represent_sequifier_object)
TrainModelDumper.add_multi_representer(BaseModel, represent_sequifier_object)
TrainModelDumper.add_representer(numpy.float64, represent_numpy_float)
TrainModelDumper.add_representer(
    numpy.float32, represent_numpy_float
)  # Add for other numpy float types if necessary
TrainModelDumper.add_representer(numpy.int64, represent_numpy_int)
TrainModelDumper.add_representer(
    numpy.int32, represent_numpy_int
)  # Add for other numpy int types if necessary
