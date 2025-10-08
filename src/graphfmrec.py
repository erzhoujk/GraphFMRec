import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ---------------------------
# 
# ---------------------------

class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class LayerNorm(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        return self.norm(x)

class Transformer_rep(nn.Module):
    def __init__(self, args):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=args.hidden_units,
            nhead=args.num_heads,
            dim_feedforward=args.hidden_units*4,
            dropout=args.dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, x, rep_item, mask_seq):
        # x: [B, L, H]
        att_out = self.encoder(x, src_key_padding_mask=mask_seq)
        return att_out, att_out  # 


# ---------------------------
# 
# ---------------------------
class GraphEncoder(nn.Module):

    def __init__(self, hidden_size):
        super(GraphEncoder, self).__init__()
        self.gc1 = nn.Linear(hidden_size, hidden_size)
        self.gc2 = nn.Linear(hidden_size, hidden_size)
        self.act = nn.ReLU()

    def forward(self, x, adj):
 
        h = self.act(adj @ self.gc1(x))
        h = adj @ self.gc2(h)
        return h  # [N, H]


# ---------------------------
# Flow Matching 
# ---------------------------
class FM_xstart(nn.Module):
    def __init__(self, hidden_size, args):
        super(FM_xstart, self).__init__()
        self.hidden_size = hidden_size
        self.graph_encoder = GraphEncoder(hidden_size)  

        self.time_embed = nn.Sequential(
            nn.Linear(hidden_size, hidden_size*4), 
            SiLU(), 
            nn.Linear(hidden_size*4, hidden_size)
        )


        self.fuse_linear = nn.Linear(hidden_size*3, hidden_size)

        self.att = Transformer_rep(args)
        self.norm_fm_rep = LayerNorm(hidden_size)
        self.dropout = nn.Dropout(args.dropout)


        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, 512), nn.Tanh(),
            nn.Linear(512, 2048), nn.Tanh(),
            nn.Linear(2048, args.item_num)
        )

    def timestep_embedding(self, timesteps, dim):

        half = dim // 2
        freqs = torch.exp(-np.log(10000) * torch.arange(0, half, dtype=torch.float32) / half)
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return embedding.to(timesteps.device)

    def forward(self, rep_item, x_t, t, mask_seq, graph_x, graph_adj):
        # 
        graph_emb = self.graph_encoder(graph_x, graph_adj)  # [N, H]

 
        graph_context = graph_emb.mean(dim=0, keepdim=True)  # [1, H]
        graph_context = graph_context.expand(rep_item.size(0), rep_item.size(1), -1)


        emb_t = self.time_embed(self.timestep_embedding(t, self.hidden_size))

  
        rep_item_New = self.fuse_linear(torch.cat(
            [rep_item, graph_context, (x_t + emb_t).unsqueeze(1)], dim=-1))

        rep_fm, encode = self.att(rep_item_New, rep_item, mask_seq)
        rep_fm = self.norm_fm_rep(self.dropout(rep_fm))

        out = rep_fm[:, -1, :]  # [B, H]
        encoded = encode[:, -1, :]  # [B, H]
        decode = self.decoder(encoded)  # [B, item_num]

        return out, decode


class FMRec(nn.Module):
    def __init__(self, args):
        super(FMRec, self).__init__()
        self.args = args
        self.hidden_size = args.hidden_units
        self.xstart_model = FM_xstart(self.hidden_size, args)

    def forward(self, item_rep, mask_seq, t_rf, x_t, graph_x, graph_adj, extra=1):

        x_0, decode_out = self.xstart_model(item_rep, x_t, t_rf*extra, mask_seq, graph_x, graph_adj)

        x_t_next = x_t + (x_0 - x_t) / t_rf[:, None]

        return x_t_next, x_0, decode_out

