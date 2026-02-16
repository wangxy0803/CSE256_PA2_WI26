import matplotlib.pyplot as plt
import torch

class Utilities:
    def __init__(self, tokenizer, model):
        self.tokenizer = tokenizer
        self.model = model

    def sanity_check(self, sentence, block_size):
        # Encode the sentence using the tokenizer
        wordids = self.tokenizer.encode(sentence)

        # Prepare the padded input for the model
        padded_sentence = wordids[:block_size] + [0] * (block_size - len(wordids))
        input_tensor = torch.tensor(padded_sentence, dtype=torch.long).unsqueeze(0)

        # Display input tensor shape
        print("Input tensor shape:", input_tensor.shape)

        # Process the input tensor through the encoder model
        self.model.eval()  # Set to eval mode
        with torch.no_grad():  # Disable gradient computation
            _,  attn_maps = self.model(input_tensor) # Ignore the output of the model, and only get the attention maps; make sure your encoder returns the attention maps

        # Display the number of attention maps
        print("Number of attention maps:", len(attn_maps))

        # Visualize and save the attention maps
        for j, attn_map in enumerate(attn_maps):
            # attn_map shape: (batch_size, n_heads, seq_len, seq_len)
            # After squeeze(0): (n_heads, seq_len, seq_len)
            
            # Check if the attention probabilities sum to 1 over rows for each head
            # Sum over the last dimension (columns) - should give 1 for each row
            total_prob_over_rows = torch.sum(attn_map[0], dim=-1)  # Shape: (n_heads, seq_len)
            
            # Check normalization for the first head
            if torch.any(total_prob_over_rows[0] < 0.99) or torch.any(total_prob_over_rows[0] > 1.01):
                print(f"Layer {j + 1}: Failed normalization test: probabilities do not sum to 1.0 over rows")
                print("Total probability over rows (first head):", total_prob_over_rows[0].detach().cpu().numpy())
            else:
                print(f"Layer {j + 1}: Attention normalization check passed!")
            
            # Convert to numpy for visualization (first head only)
            att_map = attn_map.squeeze(0).detach().cpu().numpy()  # Remove batch dimension: (n_heads, seq_len, seq_len)

            # Create a heatmap of the attention map (show first head)
            fig, ax = plt.subplots(figsize=(10, 8))
            cax = ax.imshow(att_map[0], cmap='hot', interpolation='nearest')  # First head
            ax.xaxis.tick_top()  
            fig.colorbar(cax, ax=ax)  
            plt.title(f"Attention Map Layer {j + 1}, Head 1")
            
            # Save the plot
            plt.savefig(f"attention_map_{j + 1}.png")
            print(f"Saved attention_map_{j + 1}.png")
            
            # Close the plot instead of showing (for non-interactive environments)
            plt.close()