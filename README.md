# Auto-Judge RAG: Cost-Efficient Meta-Judgment Routing

A research prototype for a cost-efficient, reliable verification system for Retrieval-Augmented Generation (RAG) pipelines. By dynamically routing answer-verification tasks between a fast, local Small Language Model (SLM) and a high-capacity Large Language Model (LLM), this framework achieves state-of-the-art verification accuracy at a fraction of the token cost.

---

## ⚠️ Limitations & Research Notice
* **Research Project**: This repository is a research prototype and is not intended for out-of-the-box production deployment. 
* **Preliminary Results**: The experimental results, although statistically significant, are **preliminary** and evaluated on a combined subset of HotpotQA and SQuAD v2.0 (2,000 samples total). Performance may vary when applied to other domains, longer context lengths, or different base RAG architectures.
* **Oracle Dependency**: The meta-router relies on the LLM (Mistral-7B) acting as a reliable oracle judge. Any bias, halluncination, or prompt brittleness in the LLM judge will propagate to the router's training labels.
* **Co-Error Failure Mode**: If both the SLM and the LLM make identical evaluation errors, the router cannot recover the correct label (i.e. the system accuracy is bounded by the joint oracle ceiling).

---

## Project Status

| Feature / Component | Status | Description / Notes |
| :--- | :---: | :--- |
| **RAG Pipeline (Retriever + Generator)** | **Complete** | Implemented embedding-based retrieval (`all-MiniLM-L6-v2`) and Flan-T5 generation with full batch-processing support. |
| **SLM Judge** | **Complete** | Deployed NLI-based verification (`DeBERTa-v3-base-mnli-fever-anli`) measuring entailment confidence and uncertainty. |
| **LLM Judge** | **Complete** | Integrated local Ollama API endpoint (`mistral` 7B) with response-caching mechanisms. |
| **Meta-Router** | **Complete** | Built Random Forest Classifier routing on entailment, uncertainty, margin of ambiguity, and generation length. |
| **Evaluation Suite** | **Complete** | Comprehensive test runner (`experiment.py`) checking accuracy, cost, recall, precision, and latency. |
| **Statistical Significance Testing** | **Complete** | Paired McNemar's test, exact binomial, and bootstrapping scripts (`real_significance.py`) across multiple seeds. |
| **Ablation Studies** | **Complete** | Assessed the impact of uncertainty and routing features (`ablation.py`). |
| **Visualization & Reporting** | **Complete** | Generated 8 publication-ready plots (`plotting.py`, `extra-plots.py`) and a comprehensive research paper (`research_paper.md`). |
| **Production API Wrapper** | *Pending* | Exposing the hybrid router as a FastAPI endpoint for integration into external applications. |
| **Multi-SLM & Multi-LLM Support** | *Pending* | Dynamic configuration to support multiple local SLMs and cloud-based LLM APIs (GPT-4, Claude) out-of-the-box. |
| **Online Continual Learning** | *Pending* | Adapting the meta-router weights dynamically based on user feedback or online corrections. |
| **Evaluation on Out-of-Domain Datasets** | *Pending* | Benchmarking on specialized domains (e.g., medical QA, legal documents). |

---

## Directory Structure
* `rag.py`: Implements `Retriever` (MiniLM) and `Generator` (Flan-T5) modules.
* `judges.py`: Core verification classes for the NLI SLM, LLM, and the Random Forest `Router`.
* `experiment.py`: Main evaluation runner executing baselines and proposed hybrid configurations.
* `ablation.py`: Executes ablation studies (with/without uncertainty features).
* `real_significance.py`: Performs statistical significance tests (McNemar, exact binomial, permutation, bootstrap CIs).
* `plotting.py` & `extra-plots.py`: Generates the figures (Pareto curves, comparison graphs, lambda sweep charts).
* `research_paper.md`: The draft research paper compiling the findings of this project.

---

## Setup & Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/yourusername/auto-judge-rag.git
   cd auto-judge-rag
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set Up Ollama**:
   * Install [Ollama](https://ollama.com/) locally.
   * Pull the Mistral model:
     ```bash
     ollama pull mistral
     ```
   * Ensure Ollama is running at `http://localhost:11434`.

---

## How to Run

* **Run Baselines & Hybrid Evaluation**:
  ```bash
  python experiment.py
  ```
* **Run Statistical Significance Suite**:
  ```bash
  python real_significance.py
  ```
* **Run Ablation Studies**:
  ```bash
  python ablation.py
  ```
* **Generate Plot Figures**:
  ```bash
  python plotting.py
  python extra-plots.py
  ```
