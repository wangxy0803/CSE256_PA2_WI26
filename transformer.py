import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism"""
    
    def __init__(self, n_embd, n_head, dropout=0.1, block_size=None, causal=False):
        super().__init__()
        assert n_embd % n_head == 0, "Embedding dimension must be divisible by number of heads"
        
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.causal = causal
        
        # Key, Query, Value projections for all heads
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
    
    def forward(self, x):
        B, T, C = x.shape  # Batch size, Sequence length, Embedding dimension
        
        # Calculate query, key, value for all heads
        Q = self.query(x)  # (B, T, C)
        K = self.key(x)    # (B, T, C)
        V = self.value(x)  # (B, T, C)
        
        # Split into multiple heads: (B, T, C) -> (B, T, n_head, head_dim) -> (B, n_head, T, head_dim)
        Q = Q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        # (B, n_head, T, head_dim) @ (B, n_head, head_dim, T) -> (B, n_head, T, T)
        attn_scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply causal mask if decoder
        if self.causal:
            attn_scores = attn_scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))
        
        # Softmax to get attention weights
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        # (B, n_head, T, T) @ (B, n_head, T, head_dim) -> (B, n_head, T, head_dim)
        out = attn_weights @ V
        
        # Concatenate heads: (B, n_head, T, head_dim) -> (B, T, n_head, head_dim) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        
        # Output projection
        out = self.resid_dropout(self.proj(out))
        
        return out, attn_weights


class FeedForward(nn.Module):
    """Position-wise feedforward network"""
    
    def __init__(self, n_embd, n_hidden, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_embd),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    """Single transformer encoder block"""
    
    def __init__(self, n_embd, n_head, n_hidden, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(n_embd, n_head, dropout, causal=False)
        self.ffn = FeedForward(n_embd, n_hidden, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x):
        # Self-attention with residual connection
        attn_out, attn_weights = self.attn(self.ln1(x))
        x = x + attn_out
        
        # Feedforward with residual connection
        x = x + self.ffn(self.ln2(x))
        
        return x, attn_weights


class DecoderBlock(nn.Module):
    """Single transformer decoder block"""
    
    def __init__(self, n_embd, n_head, n_hidden, dropout=0.1, block_size=32):
        super().__init__()
        self.attn = MultiHeadAttention(n_embd, n_head, dropout, block_size=block_size, causal=True)
        self.ffn = FeedForward(n_embd, n_hidden, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x):
        # Masked self-attention with residual connection
        attn_out, attn_weights = self.attn(self.ln1(x))
        x = x + attn_out
        
        # Feedforward with residual connection
        x = x + self.ffn(self.ln2(x))
        
        return x, attn_weights


class TransformerEncoder(nn.Module):
    """Transformer Encoder for classification task"""
    
    def __init__(self, vocab_size, n_embd, n_head, n_layer, n_hidden, block_size, dropout=0.1):
        super().__init__()
        self.n_embd = n_embd
        self.block_size = block_size
        
        # Token and position embeddings
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        
        # Transformer encoder blocks
        self.blocks = nn.ModuleList([
            EncoderBlock(n_embd, n_head, n_hidden, dropout) 
            for _ in range(n_layer)
        ])
        
        # Layer normalization
        self.ln_f = nn.LayerNorm(n_embd)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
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
        
        # Get token embeddings
        token_emb = self.token_embedding(x)  # (B, T, n_embd)
        
        # Get position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=x.device).unsqueeze(0)  # (1, T)
        pos_emb = self.position_embedding(pos)  # (1, T, n_embd)
        
        # Combine token and position embeddings
        x = self.dropout(token_emb + pos_emb)
        
        # Pass through encoder blocks
        attn_maps = []
        for block in self.blocks:
            x, attn_weights = block(x)
            attn_maps.append(attn_weights)
        
        # Final layer norm
        x = self.ln_f(x)
        
        return x, attn_maps
    
    def get_num_params(self):
        """Return the number of parameters in the model"""
        return sum(p.numel() for p in self.parameters())


class TransformerDecoder(nn.Module):
    """Transformer Decoder for language modeling task"""
    
    def __init__(self, vocab_size, n_embd, n_head, n_layer, n_hidden, block_size, dropout=0.1):
        super().__init__()
        self.n_embd = n_embd
        self.block_size = block_size
        self.vocab_size = vocab_size
        
        # Token and position embeddings
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        
        # Transformer decoder blocks
        self.blocks = nn.ModuleList([
            DecoderBlock(n_embd, n_head, n_hidden, dropout, block_size) 
            for _ in range(n_layer)
        ])
        
        # Layer normalization
        self.ln_f = nn.LayerNorm(n_embd)
        
        # Language modeling head
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Weight tying (optional but recommended)
        self.token_embedding.weight = self.lm_head.weight
        
        # Initialize weights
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
        
        # Get token embeddings
        token_emb = self.token_embedding(x)  # (B, T, n_embd)
        
        # Get position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=x.device).unsqueeze(0)  # (1, T)
        pos_emb = self.position_embedding(pos)  # (1, T, n_embd)
        
        # Combine token and position embeddings
        x = self.dropout(token_emb + pos_emb)
        
        # Pass through decoder blocks
        attn_maps = []
        for block in self.blocks:
            x, attn_weights = block(x)
            attn_maps.append(attn_weights)
        
        # Final layer norm
        x = self.ln_f(x)
        
        # Language modeling head
        logits = self.lm_head(x)  # (B, T, vocab_size)
        
        # Compute loss if targets are provided
        if targets is not None:
            # Reshape for cross entropy: (B*T, vocab_size) and (B*T)
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
            return loss
        
        return logits, attn_maps
    
    def get_num_params(self):
        """Return the number of parameters in the model"""
        return sum(p.numel() for p in self.parameters())


class SimpleClassifier(nn.Module):
    """Simple feedforward classifier for speech classification"""
    
    def __init__(self, encoder, n_input, n_hidden, n_output):
        super().__init__()
        self.encoder = encoder
        self.fc1 = nn.Linear(n_input, n_hidden)
        self.fc2 = nn.Linear(n_hidden, n_output)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # Pass through encoder
        encoder_out, attn_maps = self.encoder(x)  # (B, T, n_embd)
        
        # Mean pooling across sequence dimension
        pooled = encoder_out.mean(dim=1)  # (B, n_embd)
        
        # Feedforward classifier
        hidden = self.relu(self.fc1(pooled))
        logits = self.fc2(hidden)
        
        return logits
    
    def get_attention_maps(self, x):
        """Get attention maps for visualization"""
        encoder_out, attn_maps = self.encoder(x)
        return attn_maps
    
    def get_num_params(self):
        """Return the number of parameters in the model"""
        return sum(p.numel() for p in self.parameters())