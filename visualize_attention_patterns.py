"""
Visualize attention patterns for Baseline, ALiBi, and Blockwise attention
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
import math

def visualize_baseline_attention():
    """Show standard full attention pattern"""
    seq_len = 16
    attention = torch.ones(seq_len, seq_len)
    
    # Add some random variation to show pattern
    torch.manual_seed(42)
    attention = torch.softmax(torch.randn(seq_len, seq_len), dim=-1)
    
    return attention.numpy(), "Baseline: Full Attention"


def visualize_alibi_bias():
    """Show ALiBi bias pattern"""
    seq_len = 16
    n_heads = 4
    
    # Compute slopes
    def get_slopes(n):
        start = (2**(-2**-(math.log2(n)-3)))
        ratio = start
        return [start*ratio**i for i in range(n)]
    
    slopes = get_slopes(n_heads)
    
    # Create position matrix
    positions = torch.arange(seq_len).unsqueeze(0)
    relative_positions = positions.transpose(0, 1) - positions
    
    # Create bias for each head
    biases = []
    for slope in slopes:
        bias = -torch.abs(relative_positions.float()) * slope
        biases.append(bias)
    
    return biases, slopes


def visualize_blockwise_mask():
    """Show blockwise sparse attention mask"""
    seq_len = 32
    window_size = 8
    block_size = 8
    
    mask = torch.zeros(seq_len, seq_len)
    
    for i in range(seq_len):
        # Local window
        start = max(0, i - window_size)
        end = i + 1  # Causal
        mask[i, start:end] = 1
        
        # Block attention
        block_id = i // block_size
        block_start = block_id * block_size
        block_end = min((block_id + 1) * block_size, seq_len)
        block_end = min(block_end, i + 1)  # Causal
        mask[i, block_start:block_end] = 1
    
    return mask.numpy(), "Blockwise: Sparse Attention"


def create_comparison_plot():
    """Create a comprehensive comparison figure"""
    fig = plt.figure(figsize=(18, 12))
    
    # 1. Baseline Attention
    ax1 = plt.subplot(3, 3, 1)
    baseline, title = visualize_baseline_attention()
    im1 = ax1.imshow(baseline, cmap='hot', interpolation='nearest')
    ax1.set_title(title, fontsize=12, fontweight='bold')
    ax1.set_xlabel('Key Position')
    ax1.set_ylabel('Query Position')
    plt.colorbar(im1, ax=ax1, fraction=0.046)
    
    # 2-5. ALiBi Biases for different heads
    biases, slopes = visualize_alibi_bias()
    for idx, (bias, slope) in enumerate(zip(biases, slopes)):
        ax = plt.subplot(3, 3, 2 + idx)
        im = ax.imshow(bias.numpy(), cmap='RdBu_r', interpolation='nearest', 
                      vmin=-8, vmax=0)
        ax.set_title(f'ALiBi Head {idx+1}\n(slope={slope:.3f})', 
                    fontsize=11, fontweight='bold')
        ax.set_xlabel('Key Position')
        ax.set_ylabel('Query Position')
        plt.colorbar(im, ax=ax, fraction=0.046)
    
    # 6. Blockwise Mask
    ax6 = plt.subplot(3, 3, 6)
    blockwise, title = visualize_blockwise_mask()
    im6 = ax6.imshow(blockwise, cmap='gray_r', interpolation='nearest')
    ax6.set_title(title, fontsize=12, fontweight='bold')
    ax6.set_xlabel('Key Position')
    ax6.set_ylabel('Query Position')
    plt.colorbar(im6, ax=ax6, fraction=0.046)
    
    # 7. Attention after adding ALiBi bias (example)
    ax7 = plt.subplot(3, 3, 7)
    # Simulate attention scores
    torch.manual_seed(42)
    scores = torch.randn(16, 16) / np.sqrt(32)  # Q @ K^T / sqrt(d_k)
    # Add ALiBi bias for head 0
    scores_with_alibi = scores + biases[0]
    attention_alibi = torch.softmax(scores_with_alibi, dim=-1)
    im7 = ax7.imshow(attention_alibi.numpy(), cmap='hot', interpolation='nearest')
    ax7.set_title('ALiBi: Attention After Bias\n(Head 1)', 
                 fontsize=11, fontweight='bold')
    ax7.set_xlabel('Key Position')
    ax7.set_ylabel('Query Position')
    plt.colorbar(im7, ax=ax7, fraction=0.046)
    
    # 8. Blockwise attention pattern detail (zoomed)
    ax8 = plt.subplot(3, 3, 8)
    blockwise_zoom = blockwise[:16, :16]
    im8 = ax8.imshow(blockwise_zoom, cmap='gray_r', interpolation='nearest')
    ax8.set_title('Blockwise: Zoom (first 16 pos)\nwindow=8, block=8', 
                 fontsize=11, fontweight='bold')
    ax8.set_xlabel('Key Position')
    ax8.set_ylabel('Query Position')
    plt.colorbar(im8, ax=ax8, fraction=0.046)
    
    # 9. Comparison of attention sparsity
    ax9 = plt.subplot(3, 3, 9)
    seq_lengths = [8, 16, 32, 64, 128]
    
    # Compute number of attended positions
    full_attended = [s**2 for s in seq_lengths]
    
    blockwise_attended = []
    for s in seq_lengths:
        # Average number of attended positions per query in blockwise
        window = min(8, s)
        block = min(8, s)
        # Rough estimate: window + block (with overlap)
        attended = min(window + block, s)
        blockwise_attended.append(attended * s)
    
    ax9.plot(seq_lengths, full_attended, 'o-', label='Full Attention', 
            linewidth=2, markersize=8)
    ax9.plot(seq_lengths, blockwise_attended, 's-', label='Blockwise (w=8, b=8)', 
            linewidth=2, markersize=8)
    ax9.set_xlabel('Sequence Length', fontsize=11)
    ax9.set_ylabel('Total Attention Operations', fontsize=11)
    ax9.set_title('Computational Complexity', fontsize=12, fontweight='bold')
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    ax9.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('attention_patterns_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved: attention_patterns_comparison.png")
    plt.close()


def create_alibi_explanation_plot():
    """Create a detailed explanation of ALiBi"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    seq_len = 16
    
    # 1. Distance Matrix
    ax = axes[0, 0]
    positions = torch.arange(seq_len).unsqueeze(0)
    distances = torch.abs(positions.transpose(0, 1) - positions).float()
    im = ax.imshow(distances.numpy(), cmap='viridis', interpolation='nearest')
    ax.set_title('Step 1: Distance Matrix |i - j|', fontweight='bold')
    ax.set_xlabel('Position j')
    ax.set_ylabel('Position i')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # 2. Slope m = 0.5 (Head 1)
    ax = axes[0, 1]
    slope = 0.5
    bias = -distances * slope
    im = ax.imshow(bias.numpy(), cmap='RdBu_r', interpolation='nearest')
    ax.set_title(f'Step 2: Apply Slope\n-m × |i-j|, m={slope}', fontweight='bold')
    ax.set_xlabel('Position j')
    ax.set_ylabel('Position i')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # 3. Add to attention scores
    ax = axes[0, 2]
    torch.manual_seed(42)
    scores = torch.randn(seq_len, seq_len) * 2
    scores_with_bias = scores + bias
    im = ax.imshow(scores_with_bias.numpy(), cmap='RdBu_r', interpolation='nearest')
    ax.set_title('Step 3: Add to Attention Scores\nscore + bias', fontweight='bold')
    ax.set_xlabel('Position j')
    ax.set_ylabel('Position i')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # 4. Softmax
    ax = axes[1, 0]
    attention = torch.softmax(scores_with_bias, dim=-1)
    im = ax.imshow(attention.numpy(), cmap='hot', interpolation='nearest')
    ax.set_title('Step 4: Softmax\nfinal attention weights', fontweight='bold')
    ax.set_xlabel('Position j')
    ax.set_ylabel('Position i')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # 5. Effect of different slopes
    ax = axes[1, 1]
    slopes = [0.5, 0.25, 0.125, 0.0625]
    colors = plt.cm.viridis(np.linspace(0, 1, len(slopes)))
    
    for slope, color in zip(slopes, colors):
        query_pos = 8
        bias_row = -distances[query_pos] * slope
        scores_row = scores[query_pos]
        final_scores = scores_row + bias_row
        attn_row = torch.softmax(final_scores, dim=-1)
        ax.plot(attn_row.numpy(), label=f'm={slope}', color=color, linewidth=2)
    
    ax.axvline(x=8, color='red', linestyle='--', alpha=0.5, label='Query pos')
    ax.set_xlabel('Key Position')
    ax.set_ylabel('Attention Weight')
    ax.set_title('Attention from Position 8\n(different slopes)', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. Comparison of methods
    ax = axes[1, 2]
    
    # Standard positional encoding
    torch.manual_seed(42)
    pos_emb = torch.randn(seq_len, 32)  # 32-dim positional embeddings
    token_emb = torch.randn(seq_len, 32)
    combined = token_emb + pos_emb
    scores_standard = combined @ combined.T
    attn_standard = torch.softmax(scores_standard, dim=-1)
    
    # ALiBi
    scores_alibi = scores + bias
    attn_alibi = torch.softmax(scores_alibi, dim=-1)
    
    query_pos = 8
    ax.plot(attn_standard[query_pos].numpy(), 'o-', label='Standard PE', 
           linewidth=2, markersize=6, alpha=0.7)
    ax.plot(attn_alibi[query_pos].numpy(), 's-', label='ALiBi (m=0.5)', 
           linewidth=2, markersize=6, alpha=0.7)
    ax.axvline(x=8, color='red', linestyle='--', alpha=0.5)
    ax.set_xlabel('Key Position')
    ax.set_ylabel('Attention Weight')
    ax.set_title('Comparison: Standard vs ALiBi\n(from position 8)', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('alibi_explanation.png', dpi=300, bbox_inches='tight')
    print("Saved: alibi_explanation.png")
    plt.close()


def create_blockwise_explanation_plot():
    """Create a detailed explanation of Blockwise attention"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    seq_len = 32
    window_size = 8
    block_size = 8
    
    # 1. Full attention (for comparison)
    ax = axes[0, 0]
    full = torch.ones(seq_len, seq_len)
    # Make it causal
    for i in range(seq_len):
        full[i, i+1:] = 0
    im = ax.imshow(full.numpy(), cmap='gray_r', interpolation='nearest')
    ax.set_title('Standard Causal Attention\n(all previous positions)', fontweight='bold')
    ax.set_xlabel('Key Position')
    ax.set_ylabel('Query Position')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Add block boundaries
    for i in range(0, seq_len, block_size):
        ax.axhline(y=i-0.5, color='red', linewidth=1, alpha=0.5)
        ax.axvline(x=i-0.5, color='red', linewidth=1, alpha=0.5)
    
    # 2. Blockwise attention
    ax = axes[0, 1]
    mask = torch.zeros(seq_len, seq_len)
    
    for i in range(seq_len):
        # Local window
        start = max(0, i - window_size)
        end = i + 1
        mask[i, start:end] = 1
        
        # Block attention
        block_id = i // block_size
        block_start = block_id * block_size
        block_end = min((block_id + 1) * block_size, seq_len)
        block_end = min(block_end, i + 1)
        mask[i, block_start:block_end] = 1
    
    im = ax.imshow(mask.numpy(), cmap='gray_r', interpolation='nearest')
    ax.set_title(f'Blockwise Sparse Attention\n(window={window_size}, block={block_size})', 
                fontweight='bold')
    ax.set_xlabel('Key Position')
    ax.set_ylabel('Query Position')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Add block boundaries
    for i in range(0, seq_len, block_size):
        ax.axhline(y=i-0.5, color='blue', linewidth=2, alpha=0.7)
        ax.axvline(x=i-0.5, color='blue', linewidth=2, alpha=0.7)
    
    # 3. Number of attended positions per query
    ax = axes[1, 0]
    
    num_attended_full = [(i + 1) for i in range(seq_len)]
    num_attended_blockwise = []
    
    for i in range(seq_len):
        count = 0
        # Local window
        start = max(0, i - window_size)
        end = i + 1
        count += (end - start)
        
        # Block (remove overlap)
        block_id = i // block_size
        block_start = block_id * block_size
        block_end = min((block_id + 1) * block_size, seq_len)
        block_end = min(block_end, i + 1)
        
        # Count unique positions
        window_positions = set(range(start, end))
        block_positions = set(range(block_start, block_end))
        total_positions = window_positions.union(block_positions)
        count = len(total_positions)
        
        num_attended_blockwise.append(count)
    
    ax.plot(num_attended_full, 'o-', label='Full Attention', linewidth=2, markersize=4)
    ax.plot(num_attended_blockwise, 's-', label='Blockwise Attention', linewidth=2, markersize=4)
    ax.set_xlabel('Query Position', fontsize=11)
    ax.set_ylabel('Number of Attended Positions', fontsize=11)
    ax.set_title('Attention Sparsity per Position', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add block boundaries
    for i in range(0, seq_len, block_size):
        ax.axvline(x=i, color='blue', linewidth=1, linestyle='--', alpha=0.3)
    
    # 4. Example: what position 20 attends to
    ax = axes[1, 1]
    
    query_pos = 20
    attended = mask[query_pos].numpy()
    
    colors = ['lightgray' if a == 0 else 'steelblue' for a in attended]
    ax.bar(range(seq_len), np.ones(seq_len), color=colors, edgecolor='black', linewidth=0.5)
    ax.axvline(x=query_pos, color='red', linewidth=3, label='Query Position')
    
    # Highlight window and block
    window_start = max(0, query_pos - window_size)
    block_id = query_pos // block_size
    block_start = block_id * block_size
    
    ax.axvspan(window_start, query_pos, alpha=0.2, color='orange', label='Local Window')
    ax.axvspan(block_start, block_start + block_size, alpha=0.2, color='green', 
              label='Block')
    
    ax.set_xlabel('Position', fontsize=11)
    ax.set_ylabel('Attended (1) or Not (0)', fontsize=11)
    ax.set_title(f'Example: Position {query_pos} Attention Pattern', fontweight='bold')
    ax.set_ylim([0, 1.5])
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('blockwise_explanation.png', dpi=300, bbox_inches='tight')
    print("Saved: blockwise_explanation.png")
    plt.close()


def main():
    """Generate all visualization plots"""
    print("Generating attention pattern visualizations...")
    
    print("\n1. Creating comprehensive comparison plot...")
    create_comparison_plot()
    
    print("\n2. Creating ALiBi explanation plot...")
    create_alibi_explanation_plot()
    
    print("\n3. Creating Blockwise explanation plot...")
    create_blockwise_explanation_plot()
    
    print("\n" + "="*60)
    print("Visualization complete! Generated files:")
    print("  - attention_patterns_comparison.png")
    print("  - alibi_explanation.png")
    print("  - blockwise_explanation.png")
    print("="*60)
    print("\nUse these figures in your report to explain the architectures!")


if __name__ == "__main__":
    main()
