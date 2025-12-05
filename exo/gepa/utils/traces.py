from typing_extensions import TypedDict
import logging
import dspy
from typing import Any
from exo.utils.str_utils import truncate_str

logger = logging.getLogger(__name__)

class CondensedTraceInputItem(TypedDict):
    predictor_name: str
    inputs: dict
    prediction: dspy.Prediction

class CondensedTraceOutputItem(TypedDict):
    predictor_name: str
    prediction: dict


def _deduplicate_list_field(
    field_values: list[Any],
    field_name: str,
    dedup_store: dict[str, dict[str, str]],
    id_counter: dict[str, int]
) -> list[dict[str, str]]:
    """
    Deduplicate list field values using ID references with incrementing integers.
    
    Args:
        field_values: List of items to deduplicate
        field_name: Name of the field (e.g., 'facts', 'constraints')
        dedup_store: Global deduplication store mapping field_name -> {content -> id}
        id_counter: Counter for generating sequential IDs per field type
    
    Returns:
        List of dictionaries with either {"id": ..., "content": ...} or {"ref": ...}
    """
    if field_name not in dedup_store:
        dedup_store[field_name] = {}
    if field_name not in id_counter:
        id_counter[field_name] = 0
    
    result = []
    for item in field_values:
        # Only deduplicate string items
        if not isinstance(item, str):
            result.append(item)
            continue
        
        # Check if we've seen this content before
        if item in dedup_store[field_name]:
            # Already seen - add reference
            existing_id = dedup_store[field_name][item]
            result.append({"ref": existing_id})
        else:
            # New content - assign next ID, store, and add full item
            id_counter[field_name] += 1
            content_id = f"{field_name}_{id_counter[field_name]}"
            dedup_store[field_name][item] = content_id
            result.append({"id": content_id, "content": item})
    
    return result


def condense_trace(trace: list[CondensedTraceInputItem]) -> list[CondensedTraceOutputItem]:
    """
    Build a compact, serializable summary of a DSPy execution trace.

    Removes inputs and keeps predictions with the following optimizations:
    - Trims 'reasoning' field to 512 characters for all traces
    - Deduplicates list fields (facts, constraints, assumptions, open_questions) 
      for reflection module traces using ID references
    - Truncates other string values to 20,000 characters

    The input should be a list of dicts with predictor_name, inputs, prediction
    
    Returns:
        A list of dictionaries with predictor_name and prediction for each step
        
    """

    condensed_trace: list[CondensedTraceOutputItem] = []
    
    # Global deduplication store for reflection module list fields
    # Structure: {field_name: {content -> id}}
    dedup_store: dict[str, dict[str, str]] = {}
    # Counter for generating sequential IDs per field type
    id_counter: dict[str, int] = {}
    
    # Fields to deduplicate for reflection module
    REFLECTION_LIST_FIELDS = {'facts', 'constraints', 'assumptions', 'open_questions'}

    # (Pdb) [item['predictor_name'] for item in trace]
    # ['reflection_module.predict.module.predict.predict', 'domain_router_module.predict.predict',
    #  'misc_action_module.predict.module.predict.predict',  # Note: consolidated action (was planner + tool_call)
    # 'review_final_answer_module.predict.predict', 'format_final_answer_module.predict.predict']

    for item in trace:
        try:
            prediction = item['prediction']
            prediction_dict = prediction.toDict()
            predictor_name = item['predictor_name']
            
            # Process each field in the prediction
            for k, v in prediction_dict.items():
                # Trim reasoning field to 512 chars for all traces
                if k == 'reasoning' and isinstance(v, str):
                    prediction_dict[k] = truncate_str(v, 512)
                # Deduplicate list fields for reflection module (match on substring)
                elif ('reflection' in predictor_name.lower() and 
                      k in REFLECTION_LIST_FIELDS and 
                      isinstance(v, list)):
                    prediction_dict[k] = _deduplicate_list_field(v, k, dedup_store, id_counter)
                # Truncate other string values
                elif isinstance(v, str):
                    prediction_dict[k] = truncate_str(v, 20_000)
            
            # mostly just want predictor name and predictions
            new_item: CondensedTraceOutputItem = {
                "predictor_name": predictor_name,
                "prediction": prediction_dict,
            }
            condensed_trace.append(new_item)

        except Exception as e:
            logger.error(f"Error condensing trace: {e}")
            continue

    return condensed_trace