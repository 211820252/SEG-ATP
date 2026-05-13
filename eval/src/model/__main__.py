import os
import uvicorn
from model.config import (
    get_model_config,
    save_model_config
)
from model.server import create_app

# Set environment variables to configure the behavior of the model
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['RAY_DEDUP_LOGS'] = '0' 
os.environ['RAY_MEMORY_MONITOR_REFRESH_MS'] = '0'
os.environ["VLLM_CONFIGURE_LOGGING"] = '0'

def main():
    model_config = get_model_config()
    save_model_config(model_config)

    # Set the CUDA_VISIBLE_DEVICES environment variable to specify which devices to use
    os.environ['CUDA_VISIBLE_DEVICES'] = model_config['devices']

    # Create the FastAPI application with the specified settings
    app = create_app(model_config)

    # Run the Uvicorn server with the specified host, port, and log level
    uvicorn.run(
        app,                                
        host=model_config['host'],                 
        port=model_config['port'],                 
        log_level=model_config['log_level'].lower(), 
        backlog=100000,               
    )

if __name__ == "__main__":
    main()
