# check_models.py
import requests
import json

def check_ollama_models():
    """Check what models are available in Ollama"""
    try:
        # First check if Ollama is running
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        
        if response.status_code == 200:
            models = response.json()
            print("Available models in Ollama:")
            print("-" * 50)
            
            if "models" in models and models["models"]:
                for model in models["models"]:
                    print(f"✓ {model['name']}")
            else:
                print("No models found. You need to pull a model.")
                print("\nTo pull a model, run in PowerShell (as Admin):")
                print("  ollama pull llama3.2:3b")
                print("  OR")
                print("  ollama pull llama3.1:8b")
                
            return True
        else:
            print(f"Error: {response.status_code}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("✗ Cannot connect to Ollama. Make sure it's running.")
        print("\nStart Ollama in PowerShell (as Admin):")
        print("  ollama serve")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    check_ollama_models()