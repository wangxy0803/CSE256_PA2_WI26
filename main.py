import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import os
import sys
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from tokenizer import SimpleTokenizer
from dataset import SpeechesClassificationDataset, LanguageModelingDataset
from transformer import TransformerEncoder, TransformerDecoder, SimpleClassifier
from utilities import Utilities

seed = 42
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

""" Hyperparameters to use for training to roughly match 
the numbers mentioned in the assignment description """
batch_size = 16  # Number of independent sequences we will process in parallel
block_size = 32  # Maximum context length for predictions
learning_rate = 1e-3  # Learning rate for the optimizer
n_embd = 64  # Embedding dimension
n_head = 2  # Number of attention heads
n_layer = 4  # Number of transformer layers

eval_interval = 100  # How often to evaluate train and test perplexity during training
max_iters = 500  # For language modeling
eval_iters = 200  # Number of iterations to evaluate perplexity on the test set

## classifier training hyperparameters
n_input = 64  # Input size for the classifier, should match the embedding size of the transformer
n_hidden = 100  # Hidden size for the classifier
n_output = 3  # Output size for the classifier, we have 3 classes
epochs_CLS = 15  # epochs for classifier training

def load_texts(directory):
    """
    This function loads all texts from the specified directory, ignoring any files with "test" in their name.
    """
    texts = []
    files = os.listdir(directory)
    for filename in files: 
        if "test" in filename:  ## don't read test files
            continue
        with open(os.path.join(directory, filename), 'r', encoding='utf-8') as file:
            texts.append(file.read())
    return texts


def collate_batch(batch):
    """ Collate a batch of data into a single tensor with padding."""
    data, labels = zip(*batch)  # Separate the data and labels
    # Pad sequences to the fixed length
    padded_sequences = pad_sequence(data, batch_first=True, padding_value=0)
    padded_sequences = padded_sequences[:, :block_size]  # Truncate if longer
    # Add padding if shorter
    padded_sequences = torch.nn.functional.pad(padded_sequences, (0, max(0, block_size - padded_sequences.shape[1])), "constant", 0)
    labels = torch.stack(labels)  
    return padded_sequences, labels


def compute_classifier_accuracy(classifier, data_loader):
    """ Compute the accuracy of the classifier on the data in data_loader."""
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
    """ Compute the perplexity of the decoderLMmodel on the data in data_loader."""
    decoderLMmodel.eval()
    losses = []
    total_loss = 0
    with torch.no_grad():
        for X, Y in data_loader:
            X, Y = X.to(device), Y.to(device)
            loss = decoderLMmodel(X, Y)  # model computes cross entropy loss
            losses.append(loss.item())
            total_loss += loss.item()
            if len(losses) >= eval_iters:
                break
    
    losses = torch.tensor(losses)
    mean_loss = losses.mean()
    perplexity = torch.exp(mean_loss).item()
    
    decoderLMmodel.train()
    return perplexity


def train_classifier(part="part1"):
    """Part 1: Train encoder with classifier"""
    print("=" * 60)
    print("PART 1: Training Encoder with Classifier")
    print("=" * 60)
    
    # Load data
    print("\nLoading data and creating tokenizer...")
    texts = load_texts('speechesdataset')
    tokenizer = SimpleTokenizer(' '.join(texts))
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    
    # Create datasets
    train_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/train_CLS.tsv")
    train_CLS_loader = DataLoader(train_CLS_dataset, batch_size=batch_size, 
                                  collate_fn=collate_batch, shuffle=True)
    
    test_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/test_CLS.tsv")
    test_CLS_loader = DataLoader(test_CLS_dataset, batch_size=batch_size,
                                 collate_fn=collate_batch, shuffle=False)
    
    # Create encoder
    encoder = TransformerEncoder(
        vocab_size=tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        n_hidden=n_hidden,
        block_size=block_size
    ).to(device)
    
    # Create classifier
    classifier = SimpleClassifier(
        encoder=encoder,
        n_input=n_input,
        n_hidden=n_hidden,
        n_output=n_output
    ).to(device)
    
    print(f"\nNumber of parameters in encoder: {encoder.get_num_params():,}")
    print(f"Number of parameters in full model: {classifier.get_num_params():,}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(classifier.parameters(), lr=learning_rate)
    
    # Training loop
    print("\n" + "=" * 60)
    print("Training...")
    print("=" * 60)
    
    epoch_accuracies = []
    
    for epoch in range(epochs_CLS):
        classifier.train()
        total_loss = 0
        
        for xb, yb in train_CLS_loader:
            xb, yb = xb.to(device), yb.to(device)
            
            # Forward pass
            outputs = classifier(xb)
            loss = criterion(outputs, yb)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # Evaluate
        train_acc = compute_classifier_accuracy(classifier, train_CLS_loader)
        test_acc = compute_classifier_accuracy(classifier, test_CLS_loader)
        epoch_accuracies.append(test_acc)
        
        avg_loss = total_loss / len(train_CLS_loader)
        print(f"Epoch {epoch + 1}/{epochs_CLS} | Loss: {avg_loss:.4f} | "
              f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")
    
    # Final evaluation
    final_test_acc = compute_classifier_accuracy(classifier, test_CLS_loader)
    print("\n" + "=" * 60)
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")
    print("=" * 60)
    
    # Sanity check - visualize attention
    print("\nGenerating attention visualizations...")
    encoder.eval()  # Set to eval mode to disable dropout
    sentence = "This is a test sentence for attention visualization."
    utilities = Utilities(tokenizer, encoder)
    utilities.sanity_check(sentence, block_size)
    
    # Save results
    results = {
        'epoch_accuracies': epoch_accuracies,
        'final_accuracy': final_test_acc,
        'num_params': encoder.get_num_params()
    }
    
    print("\nEpoch-wise accuracies:")
    for i, acc in enumerate(epoch_accuracies, 1):
        print(f"Epoch {i}: {acc:.2f}%")
    
    return classifier, results


def train_decoder(part="part2"):
    """Part 2: Train decoder for language modeling"""
    print("\n" + "=" * 60)
    print("PART 2: Training Decoder for Language Modeling")
    print("=" * 60)
    
    # Load data
    print("\nLoading data and creating tokenizer...")
    texts = load_texts('speechesdataset')
    tokenizer = SimpleTokenizer(' '.join(texts))
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    
    # Training data
    with open("speechesdataset/train_LM.txt", 'r', encoding='utf-8') as f:
        lmtrainText = f.read()
    train_LM_dataset = LanguageModelingDataset(tokenizer, lmtrainText, block_size)
    train_LM_loader = DataLoader(train_LM_dataset, batch_size=batch_size, shuffle=True)
    
    # Test data for different politicians
    test_datasets = {}
    test_loaders = {}
    for politician, filename in [('obama', 'test_LM_obama.txt'), 
                                  ('wbush', 'test_LM_wbush.txt'),
                                  ('hbush', 'test_LM_hbush.txt')]:
        with open(f"speechesdataset/{filename}", 'r', encoding='utf-8') as f:
            text = f.read()
        test_datasets[politician] = LanguageModelingDataset(tokenizer, text, block_size)
        test_loaders[politician] = DataLoader(test_datasets[politician], batch_size=batch_size, shuffle=False)
    
    # Create decoder
    decoder = TransformerDecoder(
        vocab_size=tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        n_hidden=n_hidden,
        block_size=block_size
    ).to(device)
    
    print(f"\nNumber of parameters in decoder: {decoder.get_num_params():,}")
    
    # Training setup
    optimizer = optim.Adam(decoder.parameters(), lr=learning_rate)
    
    # Training loop
    print("\n" + "=" * 60)
    print("Training...")
    print("=" * 60)
    
    iteration_perplexities = []
    
    decoder.train()
    for i, (xb, yb) in enumerate(train_LM_loader):
        if i >= max_iters:
            break
        
        xb, yb = xb.to(device), yb.to(device)
        
        # Forward pass
        loss = decoder(xb, yb)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Log progress
        if (i + 1) % 100 == 0 or i == 0:
            train_perplexity = compute_perplexity(decoder, train_LM_loader, eval_iters=50)
            iteration_perplexities.append((i + 1, train_perplexity))
            print(f"Iteration {i + 1}/{max_iters} | Loss: {loss.item():.4f} | "
                  f"Train Perplexity: {train_perplexity:.2f}")
    
    # Final evaluation
    print("\n" + "=" * 60)
    print("Final Evaluation")
    print("=" * 60)
    
    train_perplexity = compute_perplexity(decoder, train_LM_loader, eval_iters=eval_iters)
    print(f"Training Perplexity: {train_perplexity:.2f}")
    
    test_perplexities = {}
    for politician, loader in test_loaders.items():
        perplexity = compute_perplexity(decoder, loader, eval_iters=eval_iters)
        test_perplexities[politician] = perplexity
        print(f"{politician.upper()} Perplexity: {perplexity:.2f}")
    
    # Sanity check - visualize attention
    print("\nGenerating attention visualizations...")
    sentence = "This is a test sentence for attention visualization."
    
    # Get attention maps
    decoder.eval()
    wordids = tokenizer.encode(sentence)
    padded_sentence = wordids[:block_size] + [0] * (block_size - len(wordids))
    input_tensor = torch.tensor(padded_sentence, dtype=torch.long).unsqueeze(0).to(device)
    
    with torch.no_grad():
        _, attn_maps = decoder(input_tensor)
    
    # Visualize first attention map
    if len(attn_maps) > 0:
        att_map = attn_maps[0].squeeze(0).detach().cpu().numpy()
        fig, ax = plt.subplots(figsize=(10, 8))
        cax = ax.imshow(att_map[0], cmap='hot', interpolation='nearest')
        ax.xaxis.tick_top()  
        fig.colorbar(cax, ax=ax)  
        plt.title("Decoder Attention Map (Layer 1, Head 1)")
        plt.savefig("decoder_attention_map.png")
        print("Saved decoder attention map to decoder_attention_map.png")
        plt.close()
    
    results = {
        'train_perplexity': train_perplexity,
        'test_perplexities': test_perplexities,
        'iteration_perplexities': iteration_perplexities,
        'num_params': decoder.get_num_params()
    }
    
    print("\nPerplexity at each checkpoint:")
    for iter_num, perp in iteration_perplexities:
        print(f"Iteration {iter_num}: {perp:.2f}")
    
    return decoder, results


def main():
    # Check command line arguments
    if len(sys.argv) > 1:
        part = sys.argv[1].lower()
    else:
        part = "all"
    
    if part == "part1" or part == "all":
        classifier, cls_results = train_classifier()
        print("\n" + "=" * 60)
        print("PART 1 SUMMARY")
        print("=" * 60)
        print(f"Final Test Accuracy: {cls_results['final_accuracy']:.2f}%")
        print(f"Encoder Parameters: {cls_results['num_params']:,}")
        print("=" * 60)
    
    if part == "part2" or part == "all":
        decoder, lm_results = train_decoder()
        print("\n" + "=" * 60)
        print("PART 2 SUMMARY")
        print("=" * 60)
        print(f"Training Perplexity: {lm_results['train_perplexity']:.2f}")
        for politician, perp in lm_results['test_perplexities'].items():
            print(f"{politician.upper()} Perplexity: {perp:.2f}")
        print(f"Decoder Parameters: {lm_results['num_params']:,}")
        print("=" * 60)
    


if __name__ == "__main__":
    main()