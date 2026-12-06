from library import *

class PositionalEncodingSeq(nn.Module):
    """
    Positional encoding for transformer, this code is the same as in pytorch tutorial and follows the original paper
    This is the sequence first version
    """
    def __init__(self, d_model, max_len=100):
        super().__init__()
        position = torch.arange(0, max_len).unsqueeze(1)  # Shape: (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)  # Apply sine to even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # Apply cosine to odd indices

        pe = pe.unsqueeze(1)  # Shape: (max_len, 1, d_model)
        # persistent=False: the table is deterministic (recomputed at init), so
        # it does not belong in checkpoints. Older checkpoints that carry it
        # are handled by strip_stale_pe() at the load sites.
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, x, has_cls=True):
        # has_cls unused; kept so the pos-encoder interface is uniform
        x = x + self.pe[:x.size(0)]
        return x
    
    
class PositionalEncoding(nn.Module):
    """
    Positiona encoding for transformer.
    This is the batch first version.
    """

    def __init__(self, d_model, max_len=5000, dropout=0.1):

        super(PositionalEncoding, self).__init__()

        self.dropout = nn.Dropout(p=dropout)

        # Traditional positional encodings with sin() and cos()
        position = torch.arange(0, max_len).unsqueeze(1) #.float()
        div = torch.exp(torch.arange(0, d_model, 2)*(-math.log(10000.0) / d_model)) # torch.exp(torch.arange(0, d_model, 2).float()
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position*div)
        pe[:, 1::2] = torch.cos(position*div)
        pe = pe.unsqueeze(0)

        # persistent=False: deterministic table, recomputed at init — keeping
        # it out of checkpoints makes the buffer size (t_samples_max) a free
        # choice at load time. strip_stale_pe() handles old checkpoints.
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, x, has_cls=True):
        # has_cls is part of the shared pos-encoder interface; start-aligned
        # tables index from 0 regardless of a CLS prefix, so it is unused here.
        x = x + self.pe[:, :x.size(1), :] #Shape = (batch, sequence, embedding)

        return self.dropout(x)
    

class LearnablePositionalEncoding(nn.Module):
    """
    Positional encoding of input. This is learnable. This can be applied for seq first model

    Args:
        d_model: the embed dim.
        dropout: the dropout value.
        max_len: the max. length of the incoming sequence.
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 100):
        super(LearnablePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        self.pe = nn.Parameter(
            torch.empty(max_len, 1, d_model)
        )
        nn.init.uniform_(self.pe, -0.02, 0.02)

    def forward(self, x, has_cls=True):
        """Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model.
            has_cls: unused; part of the shared pos-encoder interface.
        Shape:
            x: [sequence length, batch size, embed dim]
            output: [sequence length, batch size, embed dim]
        """

        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)


class EndAlignedPositionalEncoding(nn.Module):
    """Sinusoidal PE indexed from the END of the table (batch-first).

    Row 0 is reserved for the CLS token (length-independent). Content of
    length L gets rows [1 + max_content - L ... max_content], so the last
    content token always receives the same row no matter the window length.
    For merger-at-end GW windows this makes the shared tail positionally
    identical across duration classes, and — because the row assignment does
    not depend on whether a CLS is present — the pretraining path (no CLS)
    and the fine-tuning path (CLS prepended) agree on content rows, unlike
    the start-aligned table.
    """

    def __init__(self, d_model, total_len, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.max_content = total_len - 1

        position = torch.arange(0, total_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(total_len, d_model)
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        pe = pe.unsqueeze(0)

        # persistent=False: deterministic table, recomputed at init;
        # strip_stale_pe() handles checkpoints that carry a stale copy.
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, x, has_cls=True):
        content_len = x.size(1) - int(has_cls)
        if content_len > self.max_content:
            raise ValueError(
                f"content length {content_len} exceeds the end-aligned PE table "
                f"({self.max_content}); check dataset.t_samples_max"
            )
        start = 1 + self.max_content - content_len
        content_pe = self.pe[:, start:1 + self.max_content]
        if has_cls:
            x = x + torch.cat((self.pe[:, :1], content_pe), dim=1)
        else:
            x = x + content_pe
        return self.dropout(x)


class NullPositionalEncoding(nn.Module):
    """Identity PE (for 'rope' and 'none' encodings).

    Applies the SAME fixed 0.1 embedding dropout as the sinusoidal baseline
    (not the config dropout) so ablations isolate the positional-encoding
    variable; pass dropout=0.0 for a true no-op. Deliberately has no `pe`
    attribute: save/load paths use that to skip the table.
    """

    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, has_cls=True):
        return self.dropout(x)

