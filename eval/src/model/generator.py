import ray
import uuid
import asyncio
import copy
from typing import Optional, List, Tuple, Dict, Union
from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams, RequestOutput, LLM
from vllm.beam_search import BeamSearchOutput
from vllm.sampling_params import BeamSearchParams
from transformers import AutoTokenizer

# Generator for tree search
@ray.remote(num_gpus=1)
class VllmTacticGenerator():
    model_path: str
    id: int
    enable_async: bool
    lock: Optional[asyncio.Lock]
    engine: Union[LLM, AsyncLLMEngine]
    tokenizer: AutoTokenizer
    default_sampling_params: SamplingParams
    default_beamsearch_params: Optional[BeamSearchParams]
    
    def __init__( 
        self,  
        model_path: str,
        id: int,
        enable_async: bool = False,
        engine_kwargs: Dict = {},
    ):
        self.model_path = model_path
        self.id = id
        self.enable_async = enable_async
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        if enable_async:
            # init vllm
            engine_args = AsyncEngineArgs(
                model=self.model_path,
                **engine_kwargs,
            )
            self.engine = AsyncLLMEngine.from_engine_args(engine_args)
            self.default_beamsearch_params = None
            self.lock = None
        else:
            self.engine = LLM(
                model=self.model_path, 
                **engine_kwargs
            )
            self.default_beamsearch_params = BeamSearchParams(
                beam_width=8,
                max_tokens=512,
            )
            self.lock = asyncio.Lock()
        
        self.max_model_len = engine_kwargs.get("max_model_len", 4096)

        self.default_sampling_params = SamplingParams(
            n=8,
            temperature=1.1,
            top_k=50,
            top_p=0.95,
            repetition_penalty=1.1,
            max_tokens=512,
            logprobs=0,
            guided_decoding=None,
            stop=["<|im_end|>"]
        )

    def _build_sampling_params(self, kwargs: Optional[Dict] = None) -> SamplingParams:
        if not kwargs:
            return self.default_sampling_params
        
        sampling_params = self.default_sampling_params.clone()
        for key, value in kwargs.items():
            setattr(sampling_params, key, value)
        return sampling_params

    async def generate(
        self,
        prompt: str,
        kwargs: Optional[Dict] = None,
    ) -> List[Tuple[str, float]]:
        sampling_params = self._build_sampling_params(kwargs)

        prompt_tokens = self.tokenizer.encode(prompt, return_tensors="pt", truncation=True)
        if prompt_tokens.size(1) + sampling_params.max_tokens > self.max_model_len:
            return []

        if self.enable_async:
            assert isinstance(self.engine, AsyncLLMEngine), "Engine is not properly initialized for asynchronous generation."
            
            async for output in self.engine.generate(
                prompt=prompt, 
                sampling_params=sampling_params,
                request_id=str(uuid.uuid4().hex),
            ):
                final_output = output

            output = final_output

        else:
            assert isinstance(self.engine, LLM), "Engine is not properly initialized for synchronous generation."

            async with self.lock:
                outputs = self.engine.generate(
                    prompts=prompt, 
                    sampling_params=sampling_params,
                    use_tqdm=False
                )
            output = outputs[0]

        if not isinstance(output, RequestOutput):
            raise ValueError(f"Expected RequestOutput, got {type(output)}")
        
        # suggestions = [
        #     (
        #         o.text.strip(), 
        #         o.cumulative_logprob or 0.0
        #     ) 
        #     for o in output.outputs
        # ]
        
        suggestions = [
            (
                o.text.strip(),
                o.cumulative_logprob / len(o.token_ids) if len(o.token_ids) > 0 else o.cumulative_logprob
            )
            for o in final_output.outputs
        ]

        buggy_keywords = ["rcases", "cases'", "simpa"]

        suggestions = [
            (text, score)
            for text, score in suggestions
            if "sorry" not in text
            and "admit" not in text
            and "native_decide" not in text
            and not (any(keyword in text for keyword in buggy_keywords) and "?_" in text)
            and not ("simpa" in text and (" _" in text or "_ " in text or "_," in text or ",_" in text))
        ]

        return suggestions
    
    def _build_beamsearch_params(self, kwargs: Optional[Dict] = None) -> BeamSearchParams:
        if not kwargs:
            return self.default_beamsearch_params
        
        beamsearch_params = copy.deepcopy(self.default_beamsearch_params)
        for key, value in kwargs.items():
            setattr(beamsearch_params, key, value)
        return beamsearch_params

    async def beam_search(
        self,
        prompt: str,
        kwargs: Optional[Dict] = None,
    ) -> List[Tuple[str, float]]:
        if self.enable_async:
            raise RuntimeError("Asynchronous beam search is not supported yet.")    
        assert isinstance(self.engine, LLM), "Engine is not properly initialized for synchronous generation."
        
        beamsearch_params = self._build_beamsearch_params(kwargs)
        prompt_tokens = self.tokenizer.encode(prompt, return_tensors="pt", truncation=True)
        if prompt_tokens.size(1) + beamsearch_params.max_tokens > self.max_model_len:
            return []

        async with self.lock:
            outputs = self.engine.beam_search(
                prompts=[{"prompt": prompt}],
                params=self._build_beamsearch_params(kwargs),
            )
        output = outputs[0]

        if not isinstance(output, BeamSearchOutput):
            raise ValueError(f"Expected BeamSearchOutput, got {type(output)}")
        
        prompt_len = len(prompt)
        # eos_len = len("<|endoftext|>")
        eos_len = len(self.tokenizer.eos_token or "")
    
        suggestions = [
            (
                o.text[prompt_len: len(o.text) - eos_len].strip(), 
                o.cum_logprob or 0.0
            ) 
            for o in output.sequences
        ]
        return suggestions