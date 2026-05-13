import os
import json
import argparse
from pathlib import Path
from typing import Dict

MODEL_CONFIG_PATH = str(Path(__file__).resolve().parent / 'model_config.json')

def get_model_config():
    # Create ArgumentParser object to handle command-line arguments
    parser = argparse.ArgumentParser(description="Generator configuration")
    
    # Argument for specifying the devices to use (e.g., '0' or '0,1,2,3')
    parser.add_argument(
        '--devices', 
        action='store', 
        type=str, 
        required=True,  # Mark this argument as required
        help="Devices to use, e.g., '0' or '0,1,2,3'"
    )
    
    # Argument to specify the model type, with choices and a default value
    parser.add_argument(
        '--model_type', 
        action='store', 
        type=str, 
        choices=['one_step', 'whole_proof'], 
        default='one_step',  # Default value if the argument is not provided
        help="Type of the model to use"
    )
    
    # Argument to specify the path to the model (this argument is required)
    parser.add_argument(
        '--model_path', 
        action='store', 
        type=str, 
        required=True,  # Mark this argument as required
        help="Path to the model"
    )

    # Argument to specify the path to the value network model
    parser.add_argument(
        '--value_network_path', 
        action='store', 
        type=str, 
        default="",  # Default value if the argument is not provided
        help="Path to the value network model"
    )
    
    # Argument for the host address, with a default value of '0.0.0.0'
    parser.add_argument(
        '--host', 
        action='store', 
        type=str, 
        default='0.0.0.0',  # Default value for host
        help="Host address"
    )
    
    # Argument for the port number, with a default value of 8007
    parser.add_argument(
        '--port', 
        action='store', 
        type=int, 
        default=8007,  # Default port number
        help="Port number"
    )

    # Argument for logging level, with choices and a default value
    parser.add_argument(
        '--log_level',
        action='store',
        type=str,
        choices=['debug', 'info', 'warning', 'error', 'critical', 'trace'],
        default='info', 
        help="Logging level",  
    )
    
    # Argument for enabling asynchronous processing (boolean flag)
    parser.add_argument(
        '--enable_async',
        action='store_true',
        help="Enable asynchronous processing"
    )
    
    dobevi_dir = str(Path(__file__).resolve().parent.parent.parent)

    # Argument for Ray's temporary directory, with a default directory path
    parser.add_argument(
        '--ray_temp_dir', 
        action='store', 
        type=str,
        default=dobevi_dir+'/server_ray_cache',  # Default temporary directory for Ray
        help="Temporary directory for Ray"
    )

    # Parse the arguments provided via the command line
    args = parser.parse_args()

    model_config = vars(args)
    model_config['num_gpus'] = len(model_config['devices'].split(','))
    model_config['num_policy_generators'] = model_config['num_gpus'] - 1 if model_config['value_network_path'] else model_config['num_gpus']
    
    if not os.path.exists(model_config['ray_temp_dir']):
        os.makedirs(model_config['ray_temp_dir'])

    return model_config

def save_model_config(model_config: Dict) -> None:
    with open(MODEL_CONFIG_PATH, 'w') as f:
        json.dump(model_config, f, indent=4)

def load_model_config() -> Dict:
    with open(MODEL_CONFIG_PATH, 'r') as f:
        model_config = json.load(f)
    return model_config