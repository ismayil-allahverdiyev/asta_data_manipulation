from asta_data.config import load_config
from audio.inspect import callback_function_inspect

configs={};

def main():
    config = load_config("configs/sources.yaml")
    configs.update(config)
    
if __name__ == "__main__":
    main()
    
    callback_function_inspect(configs)