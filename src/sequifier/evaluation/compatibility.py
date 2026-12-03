"""Resolved scoring contracts for supervised best-model selection."""


def evaluation_batch_size(phase):
    evaluation = phase.evaluation
    if evaluation is not None and evaluation.batch_size is not None:
        return evaluation.batch_size
    return phase.batch_size


def evaluation_contract(config, phase_index):
    """Compare phases of one run, where each dataset name fixes its storage and interface."""
    phase = config.training_plan[phase_index]
    if phase.algorithm != "supervised" or phase.evaluation_monitor is None:
        return None
    sources = []
    for source in phase.evaluation_sources:
        interface = config.dataset_interface(source.dataset)
        learning = phase.learning.datasets.get(source.dataset)
        if learning is None:
            return None
        sources.append(
            {
                "source": source.source,
                "parts": source.parts,
                "criterion": learning.criterion,
                "class_weights": learning.class_weights,
                "loss_weights": {
                    target: (learning.loss_weights or {}).get(target, 1.0)
                    for target in interface.target_columns
                },
            }
        )
    options = config.execution.options
    return {
        "monitor": phase.evaluation_monitor.model_dump(mode="json"),
        "sources": sources,
        "objective": phase.learning.objective_name(options.training_objective),
        "window_stride": phase.learning.window_stride,
        "generation_steps": phase.learning.generation_steps,
        "bert_spec": phase.learning.bert_spec.model_dump(mode="json")
        if phase.learning.bert_spec is not None
        else None,
        # EvaluationService seeds corruption by phase, epoch and batch index.
        "mask_seed_phase": phase_index
        if options.training_objective == "bert"
        else None,
        "next_occurrence_config": phase.learning.next_occurrence_config.model_dump(
            mode="json"
        )
        if phase.learning.next_occurrence_config is not None
        else None,
        "batch_size": evaluation_batch_size(phase),
    }


def compatible_supervised_phases(config, previous_index, current_index):
    current = config.training_plan[current_index]
    if current.model_selection.scope == "phase":
        return False
    previous = evaluation_contract(config, previous_index)
    return previous is not None and previous == evaluation_contract(
        config, current_index
    )
