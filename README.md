# SSC-TypingGen: Constraint-Based LLM for Exam-Ready Content

### 📌 Overview
SSC-TypingGen is a specialized AI pipeline designed to generate formal editorial paragraphs for SSC-CGL typing tests. Unlike standard LLMs, this model is fine-tuned to respect strict technical constraints, such as **exact keystroke counts** and **specific topic keywords**, ensuring the generated content perfectly matches the requirements of Indian government competitive exams.

### 🚀 Key Features
* **Precision Constraint Engine**: Engineered a custom generation pipeline that accepts a "Target Keystroke" input, allowing the model to produce text within the specific length required for official typing practice.
* **Advanced Fine-Tuning**: Utilized **Unsloth** and **LoRA** (Low-Rank Adaptation) to fine-tune a **Llama-3.2-3B** model, achieving high-performance results on limited compute resources.
* **Automated Data Pipeline**: Developed a preprocessing suite that auto-detects 10 different editorial topics (e.g., Economic Policy, Judicial Rulings) and extracts complex keywords to serve as training constraints.
* **Typing-Friendly Normalization**: Implemented a cleaning layer to convert non-standard characters (like '₹' to 'Rs.') and remove invisible Unicode artifacts, ensuring all generated text is compatible with standard QWERTY typing interfaces.
* **Real-Time Deployment**: Includes a production-ready **FastAPI** wrapper and **ngrok** integration to serve the model as a public API for web frontends.

### 🛠️ Technical Stack
* **Model**: Llama-3.2-3B (Fine-tuned via Unsloth/LoRA).
* **Languages**: Python (AI/Data), JavaScript (Web Integration).
* **Libraries**: PyTorch, Transformers, FastAPI, NLTK, uvicorn.
* **Dataset**: 7,400+ editorials from *The Hindu* and *The Indian Express*.

### 📂 Project Structure
* `preProce1.py`: The data engineering backbone. Handles text normalization, keyword extraction, and auto-labeling.
* `train.ipynb`: The training notebook documenting the LoRA fine-tuning process, hyperparameters, and model saving.
* `deployee.ipynb`: The inference and deployment script using FastAPI to create a bridge between the model and the UI.

### ⚙️ Installation & Usage
1. **Clone the repository**:
   ```bash
   git clone https://github.com/Gopesh01-hub/SSC-TypingGen
### 🔑 How to Get Required Tokens

To run this pipeline, you need to generate your own credentials. **Do not share these tokens publicly.**

#### 1. Hugging Face Token (for Model Access)
Used in `train.ipynb` to download the Llama-3.2 base model and upload adapters.
* Go to [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
* Click **"New token"**.
* Set the Type to **"Write"**.
* Copy the token and paste it into the `login()` function in the notebook.

#### 2. Ngrok Auth Token (for API Deployment)
Used in `deployee.ipynb` to create a public URL for your local/Colab server.
* Sign up at [ngrok.com](https://ngrok.com/).
* Go to your **Dashboard** and click on **"Your Authtoken"** in the left sidebar.
* Copy the token and paste it into the `conf.get_default().auth_token` variable.

#### 3. Weights & Biases API Key (for Experiment Tracking)
Used in `train.ipynb` to monitor training loss and GPU usage.
* Log in to [wandb.ai](https://wandb.ai/authorize).
* Copy the API key provided on the authorize page.
* Paste it when prompted in the terminal during the `trainer.train()` execution.