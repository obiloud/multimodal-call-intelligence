# **Multimodal Call Intelligence Training System (Streaming Simulation)**

This project demonstrates a proof-of-concept PyTorch implementation for a multi-task learning system designed for Call Intelligence. It uses a single Convolutional Neural Network (CNN) backbone to simultaneously predict four distinct outputs from raw audio features: Sentiment, Intent, Text Summarization Embedding, and Automatic Speech Recognition (ASR) sequence.  
The implementation utilizes streaming data loading from the Hugging Face `datasets` library to handle large audio datasets efficiently, along with multiprocessing best practices to prevent common serialization errors.

## **🚀 Key Features**

* **Multitask Architecture:** A single CNN backbone optimized for shared feature extraction across four downstream tasks.  
* **Streaming Data Pipeline:** Uses `datasets.load_dataset(..., streaming=True)` for memory-efficient loading of large audio corpora.  
* **Robust Multiprocessing:** Segregates heavy initialization and worker-side functions into a separate utility module (`multimodal_utils.py`) to avoid the `AttributeError: Can't get attribute '...' on <module '__main__'>` common with PyTorch's `spawn` process start method.  
* **Custom Worker Initialization:** Implements `worker_init_fn` to load non-serializable Hugging Face and Sentence Transformer models *separately* within each data loading worker.

## **📁 Project Structure**

The project is split into two files to ensure the `DataLoader` workers can correctly import and run the data processing functions.  

* **`multimodal_training_system_main.py`** Defines the MultiTaskCallIntelligenceCNN model, the training loop (`train_epoch`), sets up the `DataLoader`, and starts the simulation within the required `if __name__ == '__main__':` block.   
* **`multimodal_utils.py`** Contains all functions referenced by the DataLoader workers: `setup_worker` (for model initialization), `engineer_features` (for creating inputs/targets), and `multimodal_data_collator` (for batching).

## **🛠️ Setup and Prerequisites**

### **1\. Environment Setup**

This project requires Python 3.8+ and several key libraries.  
```
# It is recommended to use a virtual environment  
python -m venv venv  
source venv/bin/activate

# Install required packages  
pip install torch torchvision torchaudio datasets transformers sentence-transformers librosa numpy
```
### **2\. Execution**

To run the simulation, execute the main script:  
```python multimodal_training_system_main.py```

### **Expected Output**

The script will first print device and worker information, followed by initialization messages from the data workers, and finally the epoch-by-epoch simulation results:  
```
Using device: cpu  
Loading AbstractTTS/PODCAST dataset in STREAMING mode...  
Using 6 workers.  
Worker 0: Initializing SentenceTransformer and Tokenizer...  
Worker 1: Initializing SentenceTransformer and Tokenizer...  
...  
Streaming pipeline ready. DataLoader workers configured successfully.

============================================================  
      Starting STREAMING Multi-Task Training Simulation  
============================================================

--- Epoch 1/3 ---  
Starting epoch, stopping after 100 samples...  
  Batch 10 | Sample Count: 160 | Total Loss: 2.5042  
Reached maximum sample limit (100). Stopping epoch.  
Epoch 1 Average Train Loss: 2.6588  
...  
Streaming Training Simulation Complete.  
============================================================
```
## **🧠 Model and Tasks**

The system trains the CNN to minimize a weighted sum of four different loss functions:

1. **Sentiment Classification:** Predicts one of three sentiment classes (happy, neutral, sad/angry/fear). **Loss:** `CrossEntropyLoss`.  
2. **Intent Classification:** Predicts one of four intent buckets based on utterance length (short, medium, long, very long). **Loss:** `CrossEntropyLoss`.  
3. **Text Summarization:** Predicts a high-dimensional vector (embedding) representing the transcription's content for summarization. **Loss:** `MSELoss` (Mean Squared Error) against a pre-calculated Sentence Transformer embedding target.  
4. **Automatic Speech Recognition (ASR):** Transcribes the audio features into a sequence of tokens. **Loss:** `CTCLoss` (Connectionist Temporal Classification).

The four losses are combined using weights defined in LOSS\_WEIGHTS:  
$$
\begin{align*}
\text{Total Loss} &= \sum_{i=1}^{4} w_i \cdot \text{Loss}_i
\end{align*}
$$

## **⚠️ Streaming Simulation Notes**

This project runs as a "Simulation" due to two factors:

1. **Sample Limit:** Training is artificially capped at 100 samples per epoch using the streaming dataloader to ensure fast execution and proof of concept.  
2. **Target Heuristics:** The targets for Sentiment and Intent are generated using simple heuristics within engineer\_features (e.g., text length or simple emotion mapping). A production system would rely on gold-standard human labels or robust, pre-trained classification models for these targets.