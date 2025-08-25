import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
import time

# ===================================================================
# This is the same inference function from Step 6
# ===================================================================


def get_answer(question, context, model, tokenizer):
    """Takes a question and context and returns the model's predicted answer."""
    inputs = tokenizer(question, context, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        start_logits = outputs.start_logits
        end_logits = outputs.end_logits

    answer_start_index = torch.argmax(start_logits)
    answer_end_index = torch.argmax(end_logits)

    predict_answer_tokens = inputs.input_ids[0,
                                             answer_start_index: answer_end_index + 1]
    return tokenizer.decode(predict_answer_tokens)

# ===================================================================
# Main Application Logic
# ===================================================================


def main():
    # --- 1. Load the fine-tuned model and tokenizer ---
    print("Loading your fine-tuned Question Answering model...")
    start_time = time.time()
    model_path = "./distilbert-finetuned-squad-final"
    try:
        model = AutoModelForQuestionAnswering.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    except OSError:
        print("\n[Error] Could not find the fine-tuned model.")
        print("Please make sure you have run the training script (run_training.py) successfully.")
        print(
            f"The script expects the model to be in a folder named '{model_path}'.")
        return  # Exit the application

    end_time = time.time()
    print(f"Model loaded successfully in {end_time - start_time:.2f} seconds.")

    # --- 2. Main interactive loop ---
    print("\n=========================================================")
    print("🤖 Interactive Question Answering Bot")
    print("=========================================================")
    print("Instructions:")
    print("1. First, you will provide a context (a paragraph of text).")
    print("2. Then, you can ask questions about that context.")
    print("3. Type 'exit' as your question to enter a new context or quit.")

    while True:
        print("\n--- Enter New Context ---")
        # Get context from user
        context = input("Please paste your context paragraph here:\n> ")

        if context.lower() == 'exit':
            break

        while True:
            # Get question from user
            print("\n--- Ask a Question about the Context ---")
            question = input("Your question:\n> ")

            if question.lower() == 'exit':
                break

            # --- 3. Get the prediction ---
            prediction = get_answer(question, context, model, tokenizer)

            # --- 4. Display the result ---
            print("\n🔍 Model's Answer:")
            print(f"'{prediction}'")
            print("-" * 30)

    print("\nThank you for using the QA Bot. Goodbye!")


# This makes the script runnable
if __name__ == "__main__":
    main()
