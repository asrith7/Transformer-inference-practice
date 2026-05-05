# Transformer Inference Practice Project

## 1. Project Overview

This is a beginner-level Python project for practicing transformer model
inference.

The project uses a pre-trained DistilBERT model from Hugging Face Transformers
to run sentiment classification on sample text inputs. It runs on CPU, measures
latency, tracks token count, prediction label, confidence score, and saves the
results to `results.csv`.

## 2. Why I Built This Project

I built this project to understand the basic inference workflow used with
transformer models.

As someone preparing for an intern-level ML Research Engineer / Inference role,
I wanted a simple project that shows I can:

- Load a pre-trained transformer model.
- Prepare text inputs with a tokenizer.
- Run model inference on CPU.
- Measure latency for different input lengths.
- Compare single-input inference with batch inference.
- Save experiment results in a structured CSV file.

This project is intentionally simple and honest. It is not an advanced research
project.

## 3. Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- DistilBERT
- CSV file output

The model used is:

```text
distilbert-base-uncased-finetuned-sst-2-english
```

This is a small pre-trained DistilBERT model fine-tuned for sentiment
classification.

## 4. What The Project Does

The script in `main.py` does the following:

- Loads the tokenizer.
- Loads the pre-trained DistilBERT text classification model.
- Runs inference on short, medium, and long text inputs.
- Runs simple batch inference on multiple text inputs at once.
- Measures latency in milliseconds.
- Tracks the number of tokens used for each input.
- Records the predicted label, such as `POSITIVE` or `NEGATIVE`.
- Records the model confidence score.
- Saves all results to `results.csv`.

The project runs on CPU so it can work on a normal laptop without a GPU.

## 5. How To Run The Project On Windows

Create a virtual environment:

```powershell
python -m venv venv
```

Activate the virtual environment:

```powershell
venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
pip install -r requirements.txt
```

Run the project:

```powershell
python main.py
```

The first run may take longer because the model files may need to download from
Hugging Face.

## 6. Sample Output Explanation

After running the project, a file named `results.csv` is created.

Example columns:

- `experiment_type`: Shows whether the row came from single-input inference or
  batch inference.
- `input_name`: Name of the sample input.
- `batch_size`: Number of text inputs processed together.
- `text_length_chars`: Length of the raw text in characters.
- `token_count`: Number of tokens passed into the model.
- `latency_ms`: Total time taken for that inference call.
- `latency_per_input_ms`: Average latency per input.
- `predicted_label`: Model prediction, such as `POSITIVE` or `NEGATIVE`.
- `confidence`: Confidence score for the predicted label.

For batch inference, the same total latency is listed for each item in the
batch, and `latency_per_input_ms` shows the average time per input.

## 7. What I Learned

From this project, I learned:

- How to load a tokenizer and model from Hugging Face.
- How raw text is converted into model inputs.
- Why `model.eval()` is used during inference.
- Why `torch.no_grad()` is used when the model is not training.
- How input length affects token count.
- How to measure simple CPU inference latency.
- How batching can process multiple inputs in one model call.
- How to save inference results to a CSV file.

## 8. Interview Explanation

A simple way to explain this project in an interview:

"I built a beginner transformer inference project using Python, PyTorch, and
Hugging Face Transformers. The project loads a pre-trained DistilBERT sentiment
classification model and runs inference on different text inputs. I tested both
single-input inference and simple batch inference. For each run, I measured
latency, counted tokens, recorded the prediction label and confidence score, and
saved the results to `results.csv`. The goal was to understand the basic
inference workflow before moving to more advanced optimization topics."

## 9. Future Learning Topics

This project does not implement advanced inference optimization techniques.

Future topics to learn after this project:

- GPU inference
- Model quantization
- Pruning
- Sparse attention
- Speculative decoding
- Serving models with an API
- Comparing throughput and latency for different batch sizes
