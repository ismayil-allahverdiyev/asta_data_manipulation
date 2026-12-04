from asta_data.config import load_config
from audio.convert import callback_function_convert

configs={};

def main():
    config = load_config("configs/sources.yaml")
    configs.update(config)
    
if __name__ == "__main__":
    main()
    
    callback_function_convert(configs)
