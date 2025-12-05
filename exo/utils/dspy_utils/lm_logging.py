import dspy
from litellm import Choices
from litellm.files.main import ModelResponse
from dspy.utils.callback import BaseCallback
from logging import getLogger
import requests
import weakref
from typing import Optional, Dict, Any, TypedDict, List, cast

logger = getLogger(__name__)

class OpenRouterGenerationData(TypedDict, total=False):
    provider_name: str
    total_cost: float
    latency: int
    native_tokens_prompt: int
    native_tokens_completion: int
    native_tokens_reasoning: int
    upstream_id: str

class OpenRouterLMCallback(BaseCallback):
    
    def __init__(self, lm: Any, api_key: str):
        self.lm_ref = weakref.ref(lm)
        self.api_key = api_key
        self.generation_data: Dict[str, OpenRouterGenerationData] = {}

    def on_lm_end(self, 
                  call_id: str,
                  outputs: Optional[List[str]],
                  exception: Optional[Exception] = None,
                  ) -> None:
        
        logger.info(f"✅ Completed OpenRouter call {call_id}")

        if exception:
            logger.error(f"❌ Error in call {call_id}: {exception}")
            return
        
        # Get LM from weak reference
        lm = self.lm_ref()
        if lm is None:
            logger.error(f"❌ LM reference is no longer valid for call {call_id}")
            return
            
        # Access the last item from LM history
        if not hasattr(lm, 'history') or not lm.history:
            logger.error(f"❌ No history available in LM for call {call_id}")
            return
            
        last_history_item = lm.history[-1]

        # Extract response from history item
        if 'response' not in last_history_item:
            logger.error(f"❌ No response in last history item for call {call_id}")
            return
            
        response: ModelResponse = last_history_item['response']

        generation_id = response.id
        logger.info(f"🔍 call_id: {call_id} Generation ID: {generation_id}")
        
        # Extract reasoning content if available
        choice = response.choices[0]
        message = choice.message if isinstance(choice, Choices) else None

        if not message:
            logger.error(f"No message in choice for call {call_id}. is choice streaming? choice type:{type(choice).__name__}")
            return

        if message.reasoning_content:
            logger.info(f"🧠 Call {call_id} Reasoning: {message.reasoning_content}")
        else:
            logger.info(f"🧠 No reasoning content in message for call {call_id}")
        
        # if we have a gen id, and outputs is missing, or empty, or is empty string, fetch generation data
        if response.id and (not outputs or (isinstance(outputs, list) and (len(outputs) == 0 or (len(outputs) == 1 and (not outputs[0] or outputs[0].strip() == ""))))):
            self.fetch_generation_data(generation_id=generation_id, call_id=call_id)
    
    def fetch_generation_data(self, generation_id: str, call_id: str) -> None:
        """
        Fetch detailed provider and cost data from OpenRouter generation endpoint
        Seems like the generation data is not available immediately after the call. info can be checked w/ generation id later.
        """
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            # https://openrouter.ai/api/v1/generation?id=gen-1749852770-4SZjBcdi4F5I4g7BoxqP
            response = requests.get(
                f"https://openrouter.ai/api/v1/generation?id={generation_id}",
                headers=headers
            )
            
            if response.status_code == 200:
                data = cast(OpenRouterGenerationData, response.json().get('data', {}))
                self.generation_data[call_id] = data
                
                # Log the rich provider data
                logger.info(f"🏢 call_id: {call_id} Provider: {data.get('provider_name', 'Unknown')}")
                logger.info(f"💰 call_id: {call_id} Total Cost: ${data.get('total_cost', 0):.6f}")
                
            else:
                logger.error(f"⚠️ call_id: {call_id} Failed to fetch generation data: {response.status_code}. Generation ID: {generation_id}")
                
        except Exception as e:
            logger.exception(f"❌ call_id: {call_id} Error fetching generation data: {e}")
    