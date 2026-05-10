# Building an LLM from Scratch - Research Assignment

This repository contains the files and experimental logs for an assignment focused on building a Large Language Model (LLM) from scratch. The model is trained on a custom text corpus created from the Harry Potter book series. 

The project involves implementing the LLM architecture (likely a transformer-based decoder), training it, and conducting various experiments to understand the impact of different hyperparameters and architectural components.

## Core Files & Implementation

*   **`Build_LLM_Scratch_Assignment_23_April.pdf`**: The original assignment instruction document detailing the tasks and requirements.
*   **`Copy_of_Live_LLMScratch_Final_(2).ipynb`**: The primary Jupyter Notebook. This contains the full implementation of the LLM architecture, the training loops, evaluation metrics, and the code used to run the various experiments.
*   **`dataset.py`**: A Python script designed to read raw text files of the 7 Harry Potter books, clean the text (removing page numbers, formatting artifacts), and merge them into a single continuous text corpus.
*   **`harry_potter.txt`**: The final compiled and cleaned dataset (approx. 6.8 MB) produced by `dataset.py`, which serves as the training data for the LLM.

## Baseline Model

*   **`baseline.txt`**: Training logs, output generations, and metrics for the baseline model configuration.
*   **`baseline_loss-plot.pdf`**: The training/validation loss curve plot for the baseline model.

## Experiments

The repository contains several sets of experiments, each systematically varying specific hyperparameters or architectural choices. For each experiment, there are individual text files containing logs/outputs for specific parameter values, alongside a consolidated comparison plot.

### Experiment 1a: Learning Rate
Investigating the effect of different learning rates on model convergence and text generation quality.
*   **Logs**: `exp1a_LR-0.0001.txt`, `exp1a_LR-0.001.txt`, `exp1a_LR-0.01.txt`
*   **Plot**: `exp1a_comparison.png`

### Experiment 1b: Number of Epochs
Observing how the model's performance scales with longer training durations.
*   **Logs**: `exp1b_Epochs-1.txt`, `exp1b_Epochs-5.txt`, `exp1b_Epochs-10.txt`, `exp1b_Epochs-25.txt`
*   **Plot**: `exp1b_epochs_comparison.png`

### Experiment 2: Number of Transformer Layers
Analyzing the impact of model depth (number of blocks/layers) on its capacity to learn language patterns.
*   **Logs**: `exp2_Layers-1.txt`, `exp2_Layers-3.txt`, `exp2_Layers-5.txt`, `exp2_Layers-7.txt`
*   **Plot**: `Exp2_comparison.png`

### Experiment 3: Number of Attention Heads
Evaluating how changing the number of parallel attention heads affects the model's representation power.
*   **Logs**: `exp3_Heads-1.txt`, `exp3_Heads-2.txt`, `exp3_Heads-4.txt`, `exp3_Heads-8.txt`
*   **Plot**: `exp3_Comparison.png`

### Experiment 4: Ablation Study
An ablation study to understand the necessity and contribution of key architectural components by systematically removing them and observing the degradation in performance.
*   **Logs**: 
    *   `exp4_No_FFN.txt` (Without Feed-Forward Networks)
    *   `exp4_No_LayerNorm.txt` (Without Layer Normalization)
    *   `exp4_No_Residual_Connections.txt` (Without Residual/Skip Connections)
*   **Plot**: `exp4_ablation_comparison.png`
