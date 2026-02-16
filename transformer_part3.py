import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ALiBiMultiHeadAttention(nn.Module):
    """
    Multi-head attention with ALiBi (Attention with Linear Biases).
    
    ALiBi adds a linear bias to attention scores based on distance:
    - No positional embeddings needed
    - Better extrapolation to longer sequences
    - Each head gets a different slope
    """
    
    def __init__(self, n_embd, n_head, dropout=0.1, block_size=None, causal=False):
        super().__init__()
        assert n_embd % n_head == 0, "Embedding dimension must be divisible by number of heads"
        
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.causal = causal
        self.block_size = block_size
        
        # Key, Query, Value projections
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        
        # Output projection
        self.proj = nn.Linear(n_embd, n_embd)
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Causal mask for decoder
        if causal and block_size is not None:
            self.register_buffer("causal_mask", 
                                torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))
        
        # ALiBi: Compute slopes for each head
        self.register_buffer("slopes", self._get_alibi_slopes(n_head))
        
        # Precompute ALiBi bias matrix (will be trimmed to sequence length)
        if block_size is not None:
            self.register_buffer("alibi_bias", self._build_alibi_bias(block_size, n_head))
    
    def _get_alibi_slopes(self, n_head):
        """
        Get slopes for ALiBi as described in the paper.
        For n heads, slopes are: 2^(-8/n * i) for i in 1..n
        """
        def get_slopes_power_of_2(n):
            start = (2**(-2**-(math.log2(n)-3)))
            ratio = start
            return [start*ratio**i for i in range(n)]
        
        # If n_head is power of 2, use direct formula
        if math.log2(n_head).is_integer():
            return torch.tensor(get_slopes_power_of_2(n_head)).unsqueeze(-1).unsqueeze(-1)
        else:
            # Otherwise, extrapolate
            closest_power_of_2 = 2**math.floor(math.log2(n_head))
            slopes = get_slopes_power_of_2(closest_power_of_2)
            extra = n_head - closest_power_of_2
            slopes.extend(get_slopes_power_of_2(2*closest_power_of_2)[::2][:extra])
            return torch.tensor(slopes).unsqueeze(-1).unsqueeze(-1)
    
    def _build_alibi_bias(self, max_len, n_head):
        """
        Build the ALiBi bias matrix.
        Shape: (1, n_head, max_len, max_len)
        
        For each position pair (i, j), the bias is: -slope * |i - j|
        """
        # Create position indices
        positions = torch.arange(max_len).unsqueeze(0)  # (1, max_len)
        # Compute relative distances: i - j
        relative_positions = positions.transpose(0, 1) - positions  # (max_len, max_len)
        
        # Apply slopes (different for each head)
        alibi = -torch.abs(relative_positions.float()).unsqueeze(0) * self.slopes  # (n_head, max_len, max_len)
        
        return alibi.unsqueeze(0)  # (1, n_head, max_len, max_len)
    
    def forward(self, x):
        B, T, C = x.shape
        
        # Calculate Q, K, V
        Q = self.query(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        K = self.key(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        V = self.value(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        attn_scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Add ALiBi bias (trim to current sequence length)
        attn_scores = attn_scores + self.alibi_bias[:, :, :T, :T]
        
        # Apply causal mask if decoder
        if self.causal:
            attn_scores = attn_scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))
        
        # Softmax and dropout
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        out = attn_weights @ V
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.proj(out))
        
        return out, attn_weights


class BlockwiseMultiHeadAttention(nn.Module):
    """
    Blockwise sparse attention pattern.
    
    Instead of attending to all previous tokens, only attend to:
    1. Tokens within a local window
    2. Tokens in the same block
    
    This reduces complexity from O(n²) to O(n * window_size)
    """
    
    def __init__(self, n_embd, n_head, dropout=0.1, block_size=None, causal=False, 
                 window_size=8, block_attention_size=8):
        super().__init__()
        assert n_embd % n_head == 0, "Embedding dimension must be divisible by number of heads"
        
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.causal = causal
        self.window_size = window_size
        self.block_attention_size = block_attention_size
        
        # Key, Query, Value projections
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        
        # Output projection
        self.proj = nn.Linear(n_embd, n_embd)
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Precompute blockwise mask
        if block_size is not None:
            self.register_buffer("blockwise_mask", 
                                self._create_blockwise_mask(block_size, window_size, 
                                                           block_attention_size, causal))
    
    def _create_blockwise_mask(self, max_len, window_size, block_size, causal):
        """
        Create a blockwise attention mask.
        
        For each position i, it can attend to:
        - Local window: [i-window_size, i] (if causal) or [i-window_size, i+window_size]
        - Block tokens: all tokens in the same block
        
        Returns a mask where 1 = can attend, 0 = cannot attend
        """
        mask = torch.zeros(max_len, max_len)
        
        for i in range(max_len):
            # Local window attention
            if causal:
                start = max(0, i - window_size)
                end = i + 1
            else:
                start = max(0, i - window_size)
                end = min(max_len, i + window_size + 1)
            mask[i, start:end] = 1
            
            # Block attention (attend to all tokens in the same block)
            block_id = i // block_size
            block_start = block_id * block_size
            block_end = min((block_id + 1) * block_size, max_len)
            
            if causal:
                # Only attend to tokens in block up to current position
                block_end = min(block_end, i + 1)
            
            mask[i, block_start:block_end] = 1
        
        return mask.view(1, 1, max_len, max_len)
    
    def forward(self, x):
        B, T, C = x.shape
        
        # Calculate Q, K, V
        Q = self.query(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        K = self.key(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        V = self.value(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        attn_scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply blockwise mask
        mask = self.blockwise_mask[:, :, :T, :T]
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax and dropout
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        out = attn_weights @ V
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.proj(out))
        
        return out, attn_weights


# ============================================================================
# Encoder variants with ALiBi and Blockwise Attention
# ============================================================================

class EncoderBlockALiBi(nn.Module):
    """Encoder block using ALiBi attention"""
    
    def __init__(self, n_embd, n_head, n_hidden, dropout=0.1, block_size=32):
        super().__init__()
        self.attn = ALiBiMultiHeadAttention(n_embd, n_head, dropout, block_size, causal=False)
        self.ffn = nn.Sequential(
            nn.Linear(n_embd, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_embd),
            nn.Dropout(dropout)
        )
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x):
        attn_out, attn_weights = self.attn(self.ln1(x))
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, attn_weights


class EncoderBlockBlockwise(nn.Module):
    """Encoder block using Blockwise attention"""
    
    def __init__(self, n_embd, n_head, n_hidden, dropout=0.1, block_size=32, 
                 window_size=8, block_attention_size=8):
        super().__init__()
        self.attn = BlockwiseMultiHeadAttention(n_embd, n_head, dropout, block_size, 
                                                causal=False, window_size=window_size,
                                                block_attention_size=block_attention_size)
        self.ffn = nn.Sequential(
            nn.Linear(n_embd, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_embd),
            nn.Dropout(dropout)
        )
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x):
        attn_out, attn_weights = self.attn(self.ln1(x))
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, attn_weights


class TransformerEncoderALiBi(nn.Module):
    """
    Transformer Encoder with ALiBi positional encoding.
    
    Key difference: NO position embeddings! ALiBi handles position via attention bias.
    """
    
    def __init__(self, vocab_size, n_embd, n_head, n_layer, n_hidden, block_size, dropout=0.1):
        super().__init__()
        self.n_embd = n_embd
        self.block_size = block_size
        
        # Only token embeddings (NO position embeddings!)
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        
        # Transformer encoder blocks with ALiBi
        self.blocks = nn.ModuleList([
            EncoderBlockALiBi(n_embd, n_head, n_hidden, dropout, block_size) 
            for _ in range(n_layer)
        ])
        
        self.ln_f = nn.LayerNorm(n_embd)
        self.dropout = nn.Dropout(dropout)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, x):
        B, T = x.shape
        
        # Only token embeddings (ALiBi handles position)
        token_emb = self.token_embedding(x)
        x = self.dropout(token_emb)
        
        # Pass through encoder blocks
        attn_maps = []
        for block in self.blocks:
            x, attn_weights = block(x)
            attn_maps.append(attn_weights)
        
        x = self.ln_f(x)
        return x, attn_maps
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


class TransformerEncoderBlockwise(nn.Module):
    """
    Transformer Encoder with Blockwise sparse attention.
    """
    
    def __init__(self, vocab_size, n_embd, n_head, n_layer, n_hidden, block_size, 
                 dropout=0.1, window_size=8, block_attention_size=8):
        super().__init__()
        self.n_embd = n_embd
        self.block_size = block_size
        
        # Token and position embeddings
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        
        # Transformer encoder blocks with Blockwise attention
        self.blocks = nn.ModuleList([
            EncoderBlockBlockwise(n_embd, n_head, n_hidden, dropout, block_size,
                                 window_size, block_attention_size) 
            for _ in range(n_layer)
        ])
        
        self.ln_f = nn.LayerNorm(n_embd)
        self.dropout = nn.Dropout(dropout)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, x):
        B, T = x.shape
        
        token_emb = self.token_embedding(x)
        pos = torch.arange(0, T, dtype=torch.long, device=x.device).unsqueeze(0)
        pos_emb = self.position_embedding(pos)
        x = self.dropout(token_emb + pos_emb)
        
        # Pass through encoder blocks
        attn_maps = []
        for block in self.blocks:
            x, attn_weights = block(x)
            attn_maps.append(attn_weights)
        
        x = self.ln_f(x)
        return x, attn_maps
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


# ============================================================================
# Decoder variants with ALiBi and Blockwise Attention
# ============================================================================

class DecoderBlockALiBi(nn.Module):
    """Decoder block using ALiBi attention with causal masking"""
    
    def __init__(self, n_embd, n_head, n_hidden, dropout=0.1, block_size=32):
        super().__init__()
        self.attn = ALiBiMultiHeadAttention(n_embd, n_head, dropout, block_size, causal=True)
        self.ffn = nn.Sequential(
            nn.Linear(n_embd, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_embd),
            nn.Dropout(dropout)
        )
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x):
        attn_out, attn_weights = self.attn(self.ln1(x))
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, attn_weights


class DecoderBlockBlockwise(nn.Module):
    """Decoder block using Blockwise attention with causal masking"""
    
    def __init__(self, n_embd, n_head, n_hidden, dropout=0.1, block_size=32,
                 window_size=8, block_attention_size=8):
        super().__init__()
        self.attn = BlockwiseMultiHeadAttention(n_embd, n_head, dropout, block_size,
                                                causal=True, window_size=window_size,
                                                block_attention_size=block_attention_size)
        self.ffn = nn.Sequential(
            nn.Linear(n_embd, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_embd),
            nn.Dropout(dropout)
        )
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x):
        attn_out, attn_weights = self.attn(self.ln1(x))
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, attn_weights


class TransformerDecoderALiBi(nn.Module):
    """Transformer Decoder with ALiBi (no positional embeddings)"""
    
    def __init__(self, vocab_size, n_embd, n_head, n_layer, n_hidden, block_size, dropout=0.1):
        super().__init__()
        self.n_embd = n_embd
        self.block_size = block_size
        self.vocab_size = vocab_size
        
        # Only token embeddings (NO position embeddings!)
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        
        # Decoder blocks with ALiBi
        self.blocks = nn.ModuleList([
            DecoderBlockALiBi(n_embd, n_head, n_hidden, dropout, block_size) 
            for _ in range(n_layer)
        ])
        
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        # Weight tying
        self.token_embedding.weight = self.lm_head.weight
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, x, targets=None):
        B, T = x.shape
        
        # Only token embeddings
        token_emb = self.token_embedding(x)
        x = self.dropout(token_emb)
        
        attn_maps = []
        for block in self.blocks:
            x, attn_weights = block(x)
            attn_maps.append(attn_weights)
        
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
            return loss
        
        return logits, attn_maps
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


class TransformerDecoderBlockwise(nn.Module):
    """Transformer Decoder with Blockwise sparse attention"""
    
    def __init__(self, vocab_size, n_embd, n_head, n_layer, n_hidden, block_size, 
                 dropout=0.1, window_size=8, block_attention_size=8):
        super().__init__()
        self.n_embd = n_embd
        self.block_size = block_size
        self.vocab_size = vocab_size
        
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        
        self.blocks = nn.ModuleList([
            DecoderBlockBlockwise(n_embd, n_head, n_hidden, dropout, block_size,
                                 window_size, block_attention_size) 
            for _ in range(n_layer)
        ])
        
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        self.token_embedding.weight = self.lm_head.weight
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, x, targets=None):
        B, T = x.shape
        
        token_emb = self.token_embedding(x)
        pos = torch.arange(0, T, dtype=torch.long, device=x.device).unsqueeze(0)
        pos_emb = self.position_embedding(pos)
        x = self.dropout(token_emb + pos_emb)
        
        attn_maps = []
        for block in self.blocks:
            x, attn_weights = block(x)
            attn_maps.append(attn_weights)
        
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
            return loss
        
        return logits, attn_maps
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())
