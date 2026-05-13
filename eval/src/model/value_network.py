import torch
import ray
import asyncio
import inspect
import traceback
from dataclasses import dataclass
from typing import Optional
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModel
)
from transformers.modeling_outputs import ModelOutput
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, Qwen2PreTrainedModel

@dataclass
class ValueOutput(ModelOutput):
    value: torch.FloatTensor = None              # [bs]
    hidden_states: Optional[tuple] = None
    attentions: Optional[tuple] = None
    past_key_values: Optional[tuple] = None

class Qwen2ForValue(Qwen2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen2Model(config)
        self.value_head = nn.Linear(config.hidden_size, 1, bias=False)
        self.post_init()

    def _pool_last_token(self, last_hidden, attention_mask=None):
        # last_hidden: [bs, seq, hidden]
        if attention_mask is None:
            return last_hidden[:, -1, :]
        idx = attention_mask.long().sum(dim=1) - 1  # [bs]
        bs = last_hidden.size(0)
        return last_hidden[torch.arange(bs, device=last_hidden.device), idx]  # [bs, hidden]

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = False, 
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> ValueOutput:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            **kwargs,
        )
        last_hidden = outputs.last_hidden_state
        pooled = self._pool_last_token(last_hidden, attention_mask)
        value = self.value_head(pooled).squeeze(-1)  # [bs]

        return ValueOutput(
            value=value,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
        )
    
@ray.remote(num_gpus=1)
class ValueNetwork:
    def __init__(self, model_path: str, id: int, max_length: int = 4096):
        torch.cuda.set_per_process_memory_fraction(0.95)
        self.id = id
        self.model = Qwen2ForValue.from_pretrained(
            model_path, 
            torch_dtype=torch.bfloat16, 
        ).to("cuda")
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.max_length = max_length
        self.lock = asyncio.Lock()

    async def get_value(self, prompt: str) -> float:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to("cuda")

        async with self.lock:
            with torch.inference_mode():
                outputs = self.model(**inputs)

        return float(outputs.value.item())
