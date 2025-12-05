import mlflow
import dspy
from dspy.utils.callback import BaseCallback
from logging import getLogger
from typing import Optional, Any, Dict

logger = getLogger(__name__)

class ModuleTaggingCallback(BaseCallback):
    """
    Callback to tag DSPy modules with their type and optional id.
    """
    
    module_type: str
    module_id: Optional[str]

    def __init__(self, module_type: str, module_id: Optional[str] = None):
        self.module_type = module_type
        self.module_id = module_id
    
    def on_module_start(
        self, 
        call_id: str, 
        instance: Any, 
        inputs: Dict[str, Any]
    ) -> None:
        # logger.warning(f"ModuleTaggingCallback.on_module_start DISABLED")
        try:
            # Check MLflow context before attempting to update trace
            active_run = mlflow.active_run()
            if active_run is None:
                raise Exception(f"No active MLflow run when trying to tag module {self.module_type}")
                
            tags = {
                "module_type": self.module_type,
            }
            if self.module_id:
                tags["module_id"] = self.module_id

            mlflow.update_current_trace(tags=tags)
            logger.info(f"Successfully updated trace for module {self.module_type} with id {self.module_id}")
                
        except Exception as e:
            logger.exception(
                f"ModuleTaggingCallback.on_module_start: Failed to tag module {self.module_type} "
                f"with id {self.module_id}: {e}"
            )

