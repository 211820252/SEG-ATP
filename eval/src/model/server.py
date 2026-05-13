import os
import ray
import asyncio
import traceback
from typing import Dict, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
from loguru import logger
from model.generator import (
    VllmTacticGenerator,
)
from model.value_network import ValueNetwork
from model.config import MODEL_CONFIG_PATH

def create_app(config: Dict) -> FastAPI:
    # Initialize ray
    ray.init(_temp_dir=config['ray_temp_dir'])
    
    # Create a round-robin scheduler to evenly distribute tasks across GPUs
    generator_index = -1  # This will keep track of the next generator to be used
    generator_lock = asyncio.Lock()  # Lock to ensure thread-safety of generator_index

    if config['value_network_path']:
        value_network_index = -1 # Index for value network
        value_network_lock = asyncio.Lock()  # Lock for value network index

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.generators = [] # Placeholder for tactic generators
        
        if config['model_type'] == 'one_step':
            engine_kwargs = {
                "trust_remote_code": True,
                "max_model_len": 4096,
                "gpu_memory_utilization": 0.95,
                "dtype": "bfloat16"
            }

            if config['value_network_path']:
                app.state.generators = [
                    VllmTacticGenerator.remote(
                        model_path=config['model_path'],
                        id=i,
                        enable_async=config['enable_async'],
                        engine_kwargs=engine_kwargs
                    )
                    for i in range(config['num_policy_generators'])
                ]
                devices_list = config['devices'].split(',')
                logger.info(f"Initialized {len(app.state.generators)} tactic generators on GPUs: {','.join(devices_list[:config['num_policy_generators']])}")
                
                app.state.value_networks = [
                    ValueNetwork.remote(
                        model_path=config['value_network_path'],
                        id=i
                    )
                    for i in range(config['num_gpus'] - config['num_policy_generators'])
                ]
                logger.info(f"Initialized {len(app.state.value_networks)} value networks on GPUs: {','.join(devices_list[config['num_policy_generators']:])}")
            
            else:
                app.state.generators = [
                    VllmTacticGenerator.remote(
                        model_path=config['model_path'],
                        id=i,
                        enable_async=config['enable_async'],
                        engine_kwargs=engine_kwargs
                    )
                    for i in range(config['num_policy_generators'])
                ]
                logger.info(f"Initialized {len(app.state.generators)} tactic generators on GPUs: {config['devices']}")
        else:
            raise NotImplementedError(f"Model type {config['model_type']} not implemented.")

        try:
            # Yield control to the FastAPI application
            yield
        finally:
            # Cleanup: kill all the Ray actors (generators)
            for actor in app.state.generators:
                ray.kill(actor)
            ray.shutdown()
            # Optionally, remove the model config file
            if os.path.exists(MODEL_CONFIG_PATH):
                os.remove(MODEL_CONFIG_PATH)

    # Create FastAPI app with lifespan context
    app = FastAPI(lifespan=lifespan)

    # Define a function to get the next generator in a round-robin manner with thread-safety
    async def get_next_generator():
        nonlocal generator_index
        async with generator_lock:
            generator_index = (generator_index + 1) % len(app.state.generators)  # Move to the next generator
        generator = app.state.generators[generator_index]
        return generator
    
    # Define a function to get the next value network in a round-robin manner with thread-safety
    async def get_value_network():
        nonlocal value_network_index
        async with value_network_lock:
            value_network_index = (value_network_index + 1) % len(app.state.value_networks)  # Move to the next value network
        value_network = app.state.value_networks[value_network_index]
        return value_network

    def create_routes(app: FastAPI, config: Dict) -> None:
        @app.get("/")
        async def root():
            return {"status": "ok"}

        class GenerateTacticsRequestBody(BaseModel):
            prompt: str
            mode: str
            kwargs: Optional[Dict]

        @app.post("/generate_tactics")
        async def generate_tactics(request_body: GenerateTacticsRequestBody):
            try:
                generator = await get_next_generator()    
            
                # Generate tactics based on the selected mode
                if request_body.mode == "sampling":
                    suggestions = await generator.generate.remote(
                        request_body.prompt,
                        request_body.kwargs
                    )
                elif request_body.mode == "beamsearch":
                    suggestions = await generator.beam_search.remote(
                        request_body.prompt,
                        request_body.kwargs
                    )
                else:
                    raise NotImplementedError(f"Mode {request_body.mode} not implemented.")

                suggestions_json = [
                    {
                        "tactic": tactic,
                        "logprob": logprob
                    }
                    for tactic, logprob in suggestions
                ]

                return {"suggestions": suggestions_json}
            
            except Exception as e:
                print(repr(e))
                raise HTTPException(status_code=500, detail=repr(e))

        class GetValueRequestBody(BaseModel):
            prompt: str

        @app.post("/get_value")
        async def get_value(request_body: GetValueRequestBody):
            try:
                value_network = await get_value_network()
                value = await value_network.get_value.remote(request_body.prompt)
                return {"value": value}
            
            except Exception as e:
                traceback.print_exc()
                print(repr(e))
                raise HTTPException(status_code=500, detail=repr(e))

    create_routes(app, config)
    return app
