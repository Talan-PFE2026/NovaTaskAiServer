import asyncio
import os
from time import perf_counter

# Temporarily force the env vars for testing diff models
os.environ["NVATASK_INTERNAL_API_KEY"] = "change-me"
os.environ["NVIDIA_BASE_URL"] = "https://integrate.api.nvidia.com/v1"

# Import from the AI service
from app.llm.providers import NvidiaChatModel
from app.core.config import Settings
from app.llm.base import PromptMessage, ChatGenerationOptions

settings = Settings()

async def evaluate_models():
    # Model 1: Llama 3.1 8B Instruct
    model_llama_8b = NvidiaChatModel(settings)
    model_llama_8b.model_name = "meta/llama-3.1-8b-instruct"
    
    # Model 2: Nemotron Mini 4B
    model_nemotron = NvidiaChatModel(settings)
    model_nemotron.model_name = "nvidia/nemotron-mini-4b-instruct"

    # Model 3: Llama 3.3 70B (Heavier Model)
    model_llama_70b = NvidiaChatModel(settings)
    model_llama_70b.model_name = "meta/llama-3.3-70b-instruct"
    
    models = {
        "Llama 3.1 (8B)": model_llama_8b,
        "Nemotron (4B)": model_nemotron,
        "Llama 3.3 (70B)": model_llama_70b,
    }
    
    test_prompts = [
        "We have a bug where the login button overlaps with the footer on mobile devices.",
        "List 3 common tasks when setting up a new PostgreSQL database.",
    ]
    
    print("\n" + "="*60)
    print(" 🤖 LLM ACCURACY & SPEED EVALUATION ")
    print("="*60)
    
    for prompt_text in test_prompts:
        print(f"\n📝 PROMPT: \"{prompt_text}\"")
        messages = [
            PromptMessage(role="system", content="Analyze the user's issue and provide a tiny, 2-bullet-point technical plan."),
            PromptMessage(role="user", content=prompt_text)
        ]
        
        for name, model in models.items():
            print(f"\nEvaluating -> {name}...")
            start = perf_counter()
            try:
                options = ChatGenerationOptions(model=model.model_name, temperature=0.2)
                response = model.generate_text(messages, options)
                elapsed = perf_counter() - start
                
                print(f"⏱️ Time: {elapsed:.2f}s")
                print(f"💬 Response:\n{response.strip()}")
            except Exception as e:
                print(f"❌ Error calling {name}: {e}")
        print("-" * 60)

if __name__ == "__main__":
    if not settings.nvidia_api_key:
        print("Missing NVIDIA_API_KEY in .env!")
    else:
        asyncio.run(evaluate_models())