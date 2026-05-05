import csv
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# This model is small enough for beginner CPU experiments and is already
# fine-tuned for sentiment classification on the SST-2 dataset.
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
RESULTS_FILE = Path("results.csv")


def load_model():
    """Load the tokenizer and model from Hugging Face."""
    print(f"Loading model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

    # eval() turns off training-only behavior like dropout.
    model.eval()

    # This project intentionally runs on CPU so it works on most laptops.
    device = torch.device("cpu")
    model.to(device)

    return tokenizer, model, device


def predict_batch(tokenizer, model, device, texts):
    """
    Run inference for one batch of text inputs.

    The measured latency includes tokenization and the model forward pass.
    That keeps the experiment simple and close to what a real application does.
    """
    start_time = time.perf_counter()

    encoded_inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )

    # Move tokenized inputs to the same device as the model.
    encoded_inputs = {
        name: tensor.to(device) for name, tensor in encoded_inputs.items()
    }

    # no_grad() saves memory because we are not training or calculating gradients.
    with torch.no_grad():
        outputs = model(**encoded_inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)
        predicted_class_ids = torch.argmax(probabilities, dim=1)

    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000

    predictions = []
    for index, class_id in enumerate(predicted_class_ids):
        class_id = class_id.item()
        label = model.config.id2label[class_id]
        confidence = probabilities[index][class_id].item()
        token_count = int(encoded_inputs["attention_mask"][index].sum().item())

        predictions.append(
            {
                "label": label,
                "confidence": confidence,
                "token_count": token_count,
            }
        )

    return predictions, latency_ms


def run_single_input_tests(tokenizer, model, device):
    """Run inference on individual inputs with different text lengths."""
    samples = [
        {
            "name": "short",
            "text": "I loved this movie.",
        },
        {
            "name": "medium",
            "text": (
                "The product worked well, arrived on time, and was easy to use. "
                "I would recommend it to a friend."
            ),
        },
        {
            "name": "long",
            "text": (
                "The restaurant had a nice location and friendly staff, but the "
                "food took a long time to arrive. Some dishes were fresh and tasty, "
                "while others felt cold and under-seasoned. Overall, the experience "
                "was mixed, and I would probably try another place next time."
            ),
        },
    ]

    rows = []

    for sample in samples:
        predictions, latency_ms = predict_batch(
            tokenizer,
            model,
            device,
            [sample["text"]],
        )
        prediction = predictions[0]

        rows.append(
            {
                "experiment_type": "single_input",
                "input_name": sample["name"],
                "batch_size": 1,
                "text_length_chars": len(sample["text"]),
                "token_count": prediction["token_count"],
                "latency_ms": round(latency_ms, 2),
                "latency_per_input_ms": round(latency_ms, 2),
                "predicted_label": prediction["label"],
                "confidence": round(prediction["confidence"], 4),
            }
        )

    return rows


def run_batch_tests(tokenizer, model, device):
    """Run a simple batching test with multiple inputs at the same time."""
    batch_texts = [
        "The tutorial was clear and helpful.",
        "The app crashed several times and felt slow.",
        "This book explains the topic in a simple way.",
        "The service was confusing and disappointing.",
    ]

    predictions, batch_latency_ms = predict_batch(
        tokenizer,
        model,
        device,
        batch_texts,
    )

    rows = []
    latency_per_input_ms = batch_latency_ms / len(batch_texts)

    for index, prediction in enumerate(predictions):
        rows.append(
            {
                "experiment_type": "batch",
                "input_name": f"batch_item_{index + 1}",
                "batch_size": len(batch_texts),
                "text_length_chars": len(batch_texts[index]),
                "token_count": prediction["token_count"],
                "latency_ms": round(batch_latency_ms, 2),
                "latency_per_input_ms": round(latency_per_input_ms, 2),
                "predicted_label": prediction["label"],
                "confidence": round(prediction["confidence"], 4),
            }
        )

    return rows


def save_results(rows):
    """Save all experiment rows to a CSV file."""
    fieldnames = [
        "experiment_type",
        "input_name",
        "batch_size",
        "text_length_chars",
        "token_count",
        "latency_ms",
        "latency_per_input_ms",
        "predicted_label",
        "confidence",
    ]

    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_results(rows):
    """Print a small summary so the user can see results in the terminal."""
    print("\nExperiment results:")
    for row in rows:
        print(
            f"{row['experiment_type']:12} | "
            f"{row['input_name']:12} | "
            f"batch={row['batch_size']} | "
            f"tokens={row['token_count']:3} | "
            f"latency={row['latency_ms']:8.2f} ms | "
            f"label={row['predicted_label']} | "
            f"confidence={row['confidence']}"
        )


def main():
    tokenizer, model, device = load_model()

    # A warm-up run makes the first measured result less affected by setup work.
    predict_batch(tokenizer, model, device, ["This is a warm-up input."])

    rows = []
    rows.extend(run_single_input_tests(tokenizer, model, device))
    rows.extend(run_batch_tests(tokenizer, model, device))

    save_results(rows)
    print_results(rows)
    print(f"\nSaved results to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
