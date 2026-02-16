import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json

from tokenizer import SimpleTokenizer
from dataset import SpeechesClassificationDataset, LanguageModelingDataset
from transformer import TransformerEncoder, TransformerDecoder, SimpleClassifier
from transformer_part3 import (
    TransformerEncoderALiBi, TransformerEncoderBlockwise,
    TransformerDecoderALiBi, TransformerDecoderBlockwise
)

seed = 42
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
batch_size = 16
block_size = 32
learning_rate = 1e-3
n_embd = 64
n_head = 2
n_layer = 4
n_hidden = 100
n_input = 64
n_output = 3
epochs_CLS = 15
max_iters = 500
eval_iters = 200

# Part 3 specific parameters
window_size = 8  # For blockwise attention
block_attention_size = 8  # Block size for blockwise attention


def load_texts(directory):
    """Load all texts from directory, ignoring test files"""
    texts = []
    files = os.listdir(directory)
    for filename in files: 
        if "test" in filename:
            continue
        with open(os.path.join(directory, filename), 'r', encoding='utf-8') as file:
            texts.append(file.read())
    return texts


def collate_batch(batch):
    """Collate a batch of data into a single tensor with padding"""
    data, labels = zip(*batch)
    padded_sequences = pad_sequence(data, batch_first=True, padding_value=0)
    padded_sequences = padded_sequences[:, :block_size]
    padded_sequences = torch.nn.functional.pad(
        padded_sequences, 
        (0, max(0, block_size - padded_sequences.shape[1])), 
        "constant", 0
    )
    labels = torch.stack(labels)  
    return padded_sequences, labels


def compute_classifier_accuracy(classifier, data_loader):
    """Compute the accuracy of the classifier"""
    classifier.eval()
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for X, Y in data_loader:
            X, Y = X.to(device), Y.to(device)
            outputs = classifier(X)
            _, predicted = torch.max(outputs.data, 1)
            total_correct += (predicted == Y).sum().item()
            total_samples += Y.size(0)
    accuracy = (100 * total_correct / total_samples)
    classifier.train()
    return accuracy


def compute_perplexity(decoderLMmodel, data_loader, eval_iters=100):
    """Compute the perplexity of the decoder"""
    decoderLMmodel.eval()
    losses = []
    with torch.no_grad():
        for X, Y in data_loader:
            X, Y = X.to(device), Y.to(device)
            loss = decoderLMmodel(X, Y)
            losses.append(loss.item())
            if len(losses) >= eval_iters:
                break
    
    losses = torch.tensor(losses)
    mean_loss = losses.mean()
    perplexity = torch.exp(mean_loss).item()
    
    decoderLMmodel.train()
    return perplexity


def train_encoder_variant(encoder, variant_name, tokenizer):
    """Train encoder variant for classification"""
    print(f"\n{'='*60}")
    print(f"Training {variant_name} Encoder for Classification")
    print(f"{'='*60}")
    
    # Load data
    train_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/train_CLS.tsv")
    train_CLS_loader = DataLoader(train_CLS_dataset, batch_size=batch_size, 
                                  collate_fn=collate_batch, shuffle=True)
    
    test_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/test_CLS.tsv")
    test_CLS_loader = DataLoader(test_CLS_dataset, batch_size=batch_size,
                                 collate_fn=collate_batch, shuffle=False)
    
    # Create classifier
    class Classifier(nn.Module):
        def __init__(self, encoder, n_input, n_hidden, n_output):
            super().__init__()
            self.encoder = encoder
            self.fc1 = nn.Linear(n_input, n_hidden)
            self.fc2 = nn.Linear(n_hidden, n_output)
            self.relu = nn.ReLU()
        
        def forward(self, x):
            encoder_out, _ = self.encoder(x)
            pooled = encoder_out.mean(dim=1)
            hidden = self.relu(self.fc1(pooled))
            logits = self.fc2(hidden)
            return logits
    
    classifier = Classifier(encoder, n_input, n_hidden, n_output).to(device)
    
    print(f"Number of parameters: {encoder.get_num_params():,}")
    
    # Training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(classifier.parameters(), lr=learning_rate)
    
    epoch_accuracies = []
    
    for epoch in range(epochs_CLS):
        classifier.train()
        total_loss = 0
        
        for xb, yb in train_CLS_loader:
            xb, yb = xb.to(device), yb.to(device)
            
            outputs = classifier(xb)
            loss = criterion(outputs, yb)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        train_acc = compute_classifier_accuracy(classifier, train_CLS_loader)
        test_acc = compute_classifier_accuracy(classifier, test_CLS_loader)
        epoch_accuracies.append(test_acc)
        
        avg_loss = total_loss / len(train_CLS_loader)
        
        if (epoch + 1) % 3 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1}/{epochs_CLS} | Loss: {avg_loss:.4f} | "
                  f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")
    
    final_test_acc = compute_classifier_accuracy(classifier, test_CLS_loader)
    print(f"\nFinal Test Accuracy: {final_test_acc:.2f}%")
    
    return {
        'variant': variant_name,
        'epoch_accuracies': epoch_accuracies,
        'final_accuracy': final_test_acc,
        'num_params': encoder.get_num_params()
    }


def train_decoder_variant(decoder, variant_name, tokenizer):
    """Train decoder variant for language modeling"""
    print(f"\n{'='*60}")
    print(f"Training {variant_name} Decoder for Language Modeling")
    print(f"{'='*60}")
    
    # Load training data
    with open("speechesdataset/train_LM.txt", 'r', encoding='utf-8') as f:
        lmtrainText = f.read()
    train_LM_dataset = LanguageModelingDataset(tokenizer, lmtrainText, block_size)
    train_LM_loader = DataLoader(train_LM_dataset, batch_size=batch_size, shuffle=True)
    
    # Load test data
    test_loaders = {}
    for politician, filename in [('obama', 'test_LM_obama.txt'), 
                                  ('wbush', 'test_LM_wbush.txt'),
                                  ('hbush', 'test_LM_hbush.txt')]:
        with open(f"speechesdataset/{filename}", 'r', encoding='utf-8') as f:
            text = f.read()
        test_dataset = LanguageModelingDataset(tokenizer, text, block_size)
        test_loaders[politician] = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Number of parameters: {decoder.get_num_params():,}")
    
    # Training
    optimizer = optim.Adam(decoder.parameters(), lr=learning_rate)
    
    iteration_perplexities = []
    
    decoder.train()
    for i, (xb, yb) in enumerate(train_LM_loader):
        if i >= max_iters:
            break
        
        xb, yb = xb.to(device), yb.to(device)
        
        loss = decoder(xb, yb)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if (i + 1) % 100 == 0 or i == 0:
            train_perplexity = compute_perplexity(decoder, train_LM_loader, eval_iters=50)
            iteration_perplexities.append((i + 1, train_perplexity))
            print(f"Iteration {i + 1}/{max_iters} | Loss: {loss.item():.4f} | "
                  f"Train Perplexity: {train_perplexity:.2f}")
    
    # Final evaluation
    train_perplexity = compute_perplexity(decoder, train_LM_loader, eval_iters=eval_iters)
    
    test_perplexities = {}
    for politician, loader in test_loaders.items():
        perplexity = compute_perplexity(decoder, loader, eval_iters=eval_iters)
        test_perplexities[politician] = perplexity
    
    print(f"\nTraining Perplexity: {train_perplexity:.2f}")
    for politician, perp in test_perplexities.items():
        print(f"{politician.upper()} Perplexity: {perp:.2f}")
    
    return {
        'variant': variant_name,
        'train_perplexity': train_perplexity,
        'test_perplexities': test_perplexities,
        'iteration_perplexities': iteration_perplexities,
        'num_params': decoder.get_num_params()
    }


def run_classification_experiments():
    """Run all classification experiments"""
    print("\n" + "="*60)
    print("PART 3: CLASSIFICATION EXPERIMENTS")
    print("="*60)
    
    texts = load_texts('speechesdataset')
    tokenizer = SimpleTokenizer(' '.join(texts))
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    
    results = []
    
    # 1. Baseline
    print("\n" + "="*60)
    print("Experiment 1: Baseline (Standard Positional Embeddings)")
    print("="*60)
    encoder_baseline = TransformerEncoder(
        vocab_size=tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        n_hidden=n_hidden,
        block_size=block_size
    ).to(device)
    results.append(train_encoder_variant(encoder_baseline, "Baseline", tokenizer))
    
    # 2. ALiBi
    print("\n" + "="*60)
    print("Experiment 2: ALiBi (Attention with Linear Biases)")
    print("="*60)
    encoder_alibi = TransformerEncoderALiBi(
        vocab_size=tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        n_hidden=n_hidden,
        block_size=block_size
    ).to(device)
    results.append(train_encoder_variant(encoder_alibi, "ALiBi", tokenizer))
    
    # 3. Blockwise
    print("\n" + "="*60)
    print("Experiment 3: Blockwise Sparse Attention")
    print("="*60)
    encoder_blockwise = TransformerEncoderBlockwise(
        vocab_size=tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        n_hidden=n_hidden,
        block_size=block_size,
        window_size=window_size,
        block_attention_size=block_attention_size
    ).to(device)
    results.append(train_encoder_variant(encoder_blockwise, "Blockwise", tokenizer))
    
    return results


def run_language_modeling_experiments():
    """Run all language modeling experiments"""
    print("\n" + "="*60)
    print("PART 3: LANGUAGE MODELING EXPERIMENTS")
    print("="*60)
    
    texts = load_texts('speechesdataset')
    tokenizer = SimpleTokenizer(' '.join(texts))
    
    results = []
    
    # 1. Baseline
    print("\n" + "="*60)
    print("Experiment 1: Baseline (Standard Positional Embeddings)")
    print("="*60)
    decoder_baseline = TransformerDecoder(
        vocab_size=tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        n_hidden=n_hidden,
        block_size=block_size
    ).to(device)
    results.append(train_decoder_variant(decoder_baseline, "Baseline", tokenizer))
    
    # 2. ALiBi
    print("\n" + "="*60)
    print("Experiment 2: ALiBi (Attention with Linear Biases)")
    print("="*60)
    decoder_alibi = TransformerDecoderALiBi(
        vocab_size=tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        n_hidden=n_hidden,
        block_size=block_size
    ).to(device)
    results.append(train_decoder_variant(decoder_alibi, "ALiBi", tokenizer))
    
    # 3. Blockwise
    print("\n" + "="*60)
    print("Experiment 3: Blockwise Sparse Attention")
    print("="*60)
    decoder_blockwise = TransformerDecoderBlockwise(
        vocab_size=tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        n_hidden=n_hidden,
        block_size=block_size,
        window_size=window_size,
        block_attention_size=block_attention_size
    ).to(device)
    results.append(train_decoder_variant(decoder_blockwise, "Blockwise", tokenizer))
    
    return results


def plot_classification_results(results):
    """Create comparison plots for classification results"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot 1: Accuracy over epochs
    for result in results:
        ax1.plot(range(1, epochs_CLS + 1), result['epoch_accuracies'], 
                marker='o', label=result['variant'])
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_title('Classification Accuracy Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Final accuracy comparison
    variants = [r['variant'] for r in results]
    accuracies = [r['final_accuracy'] for r in results]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    bars = ax2.bar(variants, accuracies, color=colors, alpha=0.7)
    ax2.set_ylabel('Test Accuracy (%)')
    ax2.set_title('Final Test Accuracy Comparison')
    ax2.set_ylim([min(accuracies) - 5, 100])
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%',
                ha='center', va='bottom')
    
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('part3_classification_comparison.png', dpi=300, bbox_inches='tight')
    print("\nSaved plot: part3_classification_comparison.png")
    plt.close()


def plot_lm_results(results):
    """Create comparison plots for language modeling results"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Training perplexity over iterations
    for result in results:
        iters, perps = zip(*result['iteration_perplexities'])
        ax1.plot(iters, perps, marker='o', label=result['variant'])
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Training Perplexity')
    ax1.set_title('Training Perplexity Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Final training perplexity
    variants = [r['variant'] for r in results]
    train_perps = [r['train_perplexity'] for r in results]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    bars = ax2.bar(variants, train_perps, color=colors, alpha=0.7)
    ax2.set_ylabel('Perplexity')
    ax2.set_title('Final Training Perplexity')
    
    for bar, perp in zip(bars, train_perps):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{perp:.1f}',
                ha='center', va='bottom')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Test perplexities by politician
    politicians = ['obama', 'wbush', 'hbush']
    x = np.arange(len(politicians))
    width = 0.25
    
    for i, result in enumerate(results):
        perps = [result['test_perplexities'][p] for p in politicians]
        ax3.bar(x + i*width, perps, width, label=result['variant'], alpha=0.7)
    
    ax3.set_xlabel('Politician')
    ax3.set_ylabel('Perplexity')
    ax3.set_title('Test Perplexity by Politician')
    ax3.set_xticks(x + width)
    ax3.set_xticklabels(['Obama', 'W. Bush', 'H. Bush'])
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Average test perplexity
    avg_test_perps = [np.mean(list(r['test_perplexities'].values())) for r in results]
    bars = ax4.bar(variants, avg_test_perps, color=colors, alpha=0.7)
    ax4.set_ylabel('Perplexity')
    ax4.set_title('Average Test Perplexity')
    
    for bar, perp in zip(bars, avg_test_perps):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{perp:.1f}',
                ha='center', va='bottom')
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('part3_lm_comparison.png', dpi=300, bbox_inches='tight')
    print("\nSaved plot: part3_lm_comparison.png")
    plt.close()


def save_results(cls_results, lm_results):
    """Save results to JSON file"""
    results = {
        'classification': cls_results,
        'language_modeling': lm_results,
        'hyperparameters': {
            'batch_size': batch_size,
            'block_size': block_size,
            'learning_rate': learning_rate,
            'n_embd': n_embd,
            'n_head': n_head,
            'n_layer': n_layer,
            'n_hidden': n_hidden,
            'epochs_CLS': epochs_CLS,
            'max_iters': max_iters,
            'window_size': window_size,
            'block_attention_size': block_attention_size
        }
    }
    
    # Convert to JSON-serializable format
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_serializable(item) for item in obj]
        elif isinstance(obj, tuple):
            return list(obj)
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        else:
            return obj
    
    results = make_serializable(results)
    
    with open('part3_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\nSaved results to: part3_results.json")


def print_summary(cls_results, lm_results):
    """Print a summary of all results"""
    print("\n" + "="*60)
    print("PART 3: FINAL SUMMARY")
    print("="*60)
    
    print("\nCLASSIFICATION RESULTS:")
    print("-" * 60)
    print(f"{'Variant':<15} {'Final Accuracy':<20} {'Parameters':<15}")
    print("-" * 60)
    for r in cls_results:
        print(f"{r['variant']:<15} {r['final_accuracy']:>6.2f}%{'':<13} {r['num_params']:>12,}")
    
    print("\n\nLANGUAGE MODELING RESULTS:")
    print("-" * 60)
    print(f"{'Variant':<15} {'Train PPL':<12} {'Avg Test PPL':<15} {'Parameters':<15}")
    print("-" * 60)
    for r in lm_results:
        avg_test = np.mean(list(r['test_perplexities'].values()))
        print(f"{r['variant']:<15} {r['train_perplexity']:>8.2f}{'':<4} {avg_test:>12.2f}{'':<3} {r['num_params']:>12,}")
    
    print("\n" + "="*60)


def main():
    """Run all Part 3 experiments"""
    
    # Run classification experiments
    cls_results = run_classification_experiments()
    plot_classification_results(cls_results)
    
    # Run language modeling experiments
    lm_results = run_language_modeling_experiments()
    plot_lm_results(lm_results)
    
    # Save results
    save_results(cls_results, lm_results)
    
    # Print summary
    print_summary(cls_results, lm_results)
    
    print("\n" + "="*60)
    print("Part 3 experiments complete!")
    print("Check the following files for results:")
    print("  - part3_classification_comparison.png")
    print("  - part3_lm_comparison.png")
    print("  - part3_results.json")
    print("="*60)


if __name__ == "__main__":
    main()
