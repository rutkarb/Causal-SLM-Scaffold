import asyncio
import json
import httpx
from typing import Dict, Any

# Import the main classes from your scaffolding library
from causal_slm_scaffold import (
    CausalReasoningPipeline,
    InterventionalQuery,
    CounterfactualQuery,
)

# --- Configuration ---
# The name of your local model as it's known by Ollama
OLLAMA_MODEL = "phi4-mini-reasoning"
# The URL for your local Ollama API endpoint
OLLAMA_URL = "http://localhost:11434/api/generate"


async def ollama_call_fn(prompt: str) -> str:
    """
    Sends a prompt to the local Ollama API and returns the model's response.
    This function connects the causal pipeline to your local model.
    """
    print("\n" + "="*20 + " PROMPT TO SLM " + "="*20)
    print(prompt)
    print("="*55 + "\n")
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            payload = {
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json"  # Constrains the model to output valid JSON
            }
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
            
            response_data = response.json()
            model_output = response_data.get("response", "")
            
            print("\n" + "="*20 + " SLM RESPONSE " + "="*20)
            print(model_output)
            print("="*56 + "\n")
            
            return model_output

        except httpx.RequestError as e:
            print(f"Error: Could not connect to Ollama API at {OLLAMA_URL}.")
            print("Please ensure Ollama is running. You can start it with `ollama serve`.")
            raise SystemExit(f"Request to Ollama failed: {e}") from e


def pretty_print_json(data: Dict[str, Any]):
    """Prints JSON data in a readable format."""
    print(json.dumps(data, indent=2))


async def main():
    """
    Main function to run the interactive causal reasoning chat.
    """
    print("--- Causal Reasoning Interactive Chat ---")
    problem_description = input("Please enter the causal problem statement:\n> ")

    # Instantiate the pipeline with our Ollama function
    pipeline = CausalReasoningPipeline(slm_call_fn=ollama_call_fn)

    try:
        # --- Foundational Stages ---
        print("\n--- STAGE 1: EXTRACTING VARIABLES ---")
        await pipeline.stage_1_extract_variables(problem_description)
        print(f"Successfully extracted {len(pipeline.extracted_variables)} variables.")

        print("\n--- STAGE 2: CONSTRUCTING CAUSAL GRAPH ---")
        await pipeline.stage_2_construct_graph(problem_description)
        print("Successfully constructed and validated the causal graph (DAG).")
        print("\n--- Foundational analysis complete. You can now ask questions. ---")

    except Exception as e:
        print(f"\nAn error occurred during setup: {e}")
        return

    # --- Interactive Loop ---
    while True:
        print("\nWhat would you like to do next?")
        print("  1. Ask an interventional question (e.g., 'What if we do X?')")
        print("  2. Ask a counterfactual question (e.g., 'What if X had been different?')")
        print("  3. Show the current causal graph")
        print("  4. Exit")
        choice = input("> ")

        if choice == '1':
            print("\n--- Interventional Query ---")
            intervention_var = input("Enter the variable to intervene on (e.g., Fertilizer): ")
            intervention_value = input(f"Enter the value to set {intervention_var} to (e.g., High): ")
            query_var = input(f"Enter the variable to query the effect on (e.g., Crop_Yield): ")
            
            query = InterventionalQuery(
                intervention_var=intervention_var,
                intervention_value=intervention_value,
                query_var=query_var
            )
            try:
                result = await pipeline.stage_3_interventional_reasoning(problem_description, query)
                print("\n--- Intervention Result ---")
                pretty_print_json(result)
            except Exception as e:
                print(f"An error occurred: {e}")

        elif choice == '2':
            print("\n--- Counterfactual Query ---")
            print("First, describe what was actually observed.")
            observed_values = {}
            while True:
                var_name = input("Enter an observed variable name (or press Enter to finish): ")
                if not var_name:
                    break
                var_value = input(f"Enter the observed value for {var_name}: ")
                observed_values[var_name] = var_value
            
            if not observed_values:
                print("At least one observation is needed for a counterfactual query.")
                continue

            print("\nNow, describe the counterfactual 'what if' scenario.")
            counterfactual_var = input("Enter the variable that would have been different: ")
            counterfactual_value = input(f"Enter the value {counterfactual_var} would have had: ")
            query_var = input("Enter the variable whose outcome you want to know: ")

            query = CounterfactualQuery(
                observed_values=observed_values,
                counterfactual_var=counterfactual_var,
                counterfactual_value=counterfactual_value,
                query_var=query_var
            )
            try:
                result = await pipeline.stage_4_counterfactual_reasoning(problem_description, query)
                print("\n--- Counterfactual Result ---")
                pretty_print_json(result)
            except Exception as e:
                print(f"An error occurred: {e}")

        elif choice == '3':
            print("\n--- Current Causal Graph ---")
            if pipeline.causal_graph:
                pretty_print_json(pipeline.causal_graph.to_dict())
            else:
                print("No causal graph has been generated yet.")

        elif choice == '4':
            print("Exiting chat. Goodbye!")
            break
        
        else:
            print("Invalid choice. Please enter a number from 1 to 4.")


if __name__ == "__main__":
    # Ensure you have httpx installed: pip install httpx
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExiting chat.")
