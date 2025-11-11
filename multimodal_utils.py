import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Audio
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
import numpy as np
import librosa
import os

# --- Configuration and Global Constants ---
SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 64
MAX_TIME_FRAMES = 125
CNN_OUTPUT_SEQUENCE_LENGTH = 31 

NUM_SENTIMENT_CLASSES = 3
NUM_INTENT_CLASSES = 4
SUMMARY_EMB_DIM = 768
MAX_VOCAB = 5000
TRANSCRIPTION_OUTPUT_DIM = MAX_VOCAB
ASR_SEQUENCE_LENGTH = CNN_OUTPUT_SEQUENCE_LENGTH

EMOTION_TO_SENTIMENT_MAP = {'happy': 0, 'sad': 2, 'angry': 2, 'neutral': 1, 'surprise': 0, 'fear': 2}
DATASET_NAME = "AbstractTTS/PODCAST"

# --- Worker-Local Global Variables ---
_worker_embedding_model = None
_worker_tokenizer = None


# --- Worker Initialization Function (CRITICAL FIX for Pickling) ---
def setup_worker(worker_id):
    """
    Initializes non-serializable objects (SentenceTransformer, Tokenizer) 
    locally within each DataLoader worker process.
    """
    global _worker_embedding_model, _worker_tokenizer

    if _worker_embedding_model is None:
        print(f"Worker {worker_id}: Initializing SentenceTransformer and Tokenizer...")
        # Use simple SentenceTransformer model for embedding
        _worker_embedding_model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)
        # Use Wav2Vec2 tokenizer for ASR target encoding
        _worker_tokenizer = AutoTokenizer.from_pretrained("facebook/wav2vec2-base-960h")
        print(f"Worker {worker_id}: Initialization complete.")


# --- Acoustic Feature Extraction ---
def extract_acoustic_features(y, sr=SAMPLE_RATE, n_mels=N_MELS, max_frames=MAX_TIME_FRAMES):
    """Extracts a padded Log-Mel Spectrogram."""
    if y is None or len(y) == 0:
        return np.zeros((n_mels, max_frames), dtype=np.float32)

    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=n_mels
    )
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    mean = np.mean(log_mel_spec)
    std = np.std(log_mel_spec)
    log_mel_spec_normalized = (log_mel_spec - mean) / (std + 1e-6)

    n_frames = log_mel_spec_normalized.shape[1]
    features = log_mel_spec_normalized
    if n_frames > max_frames:
        features = log_mel_spec_normalized[:, :max_frames]
    elif n_frames < max_frames:
        padding_width = max_frames - n_frames
        features = np.pad(
            log_mel_spec_normalized,
            ((0, 0), (0, padding_width)),
            mode='constant',
            constant_values=mean
        )

    return features.astype(np.float32)


# --- Feature Engineering ---
def engineer_features(example):
    """
    Function to process the raw audio/text into the required inputs and targets.
    """
    # Access worker-local models
    embedding_model = _worker_embedding_model
    tokenizer = _worker_tokenizer

    if embedding_model is None or tokenizer is None:
        # This check should ideally not fail if setup_worker runs correctly.
        raise RuntimeError("Worker models not initialized. Check worker_init_fn execution.")

    # --- Y_sentiment (Target 1) ---
    emotion = example.get('major_emotion', 'neutral').lower()
    example['Y_sentiment'] = np.int64(EMOTION_TO_SENTIMENT_MAP.get(emotion, 1)) 

    # --- Y_intent (Target 2) ---
    text_length = len(example.get('transcription', ''))
    if text_length < 20: intent_index = 0
    elif text_length < 50: intent_index = 1
    elif text_length < 100: intent_index = 2
    else: intent_index = 3
    example['Y_intent'] = np.int64(intent_index)

    # --- Y_summary_emb (Target 3) ---
    example['Y_summary_emb'] = embedding_model.encode(example['transcription']).astype(np.float32)

    # --- Y_asr_seq (Target 4) ---
    target_encodings = tokenizer(example['transcription'], return_tensors="pt")
    example['Y_asr_seq'] = target_encodings["input_ids"].squeeze(0).long()

    # --- X_audio (Input) ---
    # FIX: Access the audio array directly. The AudioDecoder object (or dictionary)
    # is guaranteed to have the 'array' key after cast_column is run.
    try:
        audio_array = example['audio']['array']
    except TypeError:
        # This error happens when the AudioDecoder object is passed but not fully resolved
        # In a streaming setup, this is a sign of incorrect data access flow
        print("Warning: Audio data access failed. Using None array.")
        audio_array = None
    except KeyError:
        # Fails if 'array' key is missing (should not happen after cast_column)
        print("Warning: 'array' key missing in audio field. Using None array.")
        audio_array = None

    example['X_audio'] = extract_acoustic_features(y=audio_array)

    return {
        'X_audio': example['X_audio'],
        'Y_sentiment': example['Y_sentiment'],
        'Y_intent': example['Y_intent'],
        'Y_summary_emb': example['Y_summary_emb'],
        'Y_asr_seq': example['Y_asr_seq']
    }


# --- Custom Data Collator ---
def multimodal_data_collator(batch):
    """
    Custom collator function for the DataLoader, batching fixed and 
    variable-length targets, and providing lengths for CTC Loss.
    """
    X_audio_list = [torch.tensor(item['X_audio'], dtype=torch.float32) for item in batch]
    Y_sentiment_list = [torch.tensor(item['Y_sentiment'], dtype=torch.long) for item in batch] 
    Y_intent_list = [torch.tensor(item['Y_intent'], dtype=torch.long) for item in batch]
    Y_summary_emb_list = [torch.tensor(item['Y_summary_emb'], dtype=torch.float32) for item in batch]
    Y_asr_seq_list = [item['Y_asr_seq'] for item in batch]

    # Collate fixed-size inputs/targets
    X_audio_batched = torch.stack(X_audio_list, dim=0).unsqueeze(1) 
    Y_sentiment_batched = torch.stack(Y_sentiment_list, dim=0) 
    Y_intent_batched = torch.stack(Y_intent_list, dim=0)
    Y_summary_emb_batched = torch.stack(Y_summary_emb_list, dim=0)

    # Collate variable-length ASR targets (for CTC Loss)
    Y_asr_seq_targets = torch.cat(Y_asr_seq_list)
    Y_asr_seq_lengths = torch.tensor([len(s) for s in Y_asr_seq_list], dtype=torch.long)

    # Audio input length (fixed based on CNN architecture output)
    X_audio_lengths = torch.full(
        (len(X_audio_list),), 
        ASR_SEQUENCE_LENGTH, 
        dtype=torch.long
    )

    return (
        X_audio_batched, 
        X_audio_lengths,
        Y_sentiment_batched, 
        Y_intent_batched, 
        Y_summary_emb_batched, 
        Y_asr_seq_targets,
        Y_asr_seq_lengths
    )
