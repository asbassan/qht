import torch
import math


# Inspired by:
#“The Role of Random Matrices in Quantum Information” (Collins & Nechita, 2016) : https://arxiv.org/abs/1603.02202
#Explains how random Haar-distributed unitary/orthogonal matrices are used to simulate quantum state evolution and sampling.
#Our torch.randn + QR → approximate Haar orthogonal.
#Mimics the random unitary rotations in a quantum measurement process.
#2. Randomized Linear Algebra for Dimensionality Reduction
#“Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions” (Halko, Martinsson & Tropp, 2011)https://arxiv.org/abs/0909.4061
#Shows how random Gaussian matrices + orthogonalization (QR) can produce efficient low-rank projections with high probability.
#Our approach is a quantum-inspired variant of these randomized SVD techniques.

#Performer / Random Feature Attention
#“Rethinking Attention with Performers” (Choromanski et al., 2021)https://arxiv.org/abs/2009.14794
#Introduces orthogonal random features for kernelized attention.
#Our QR step ensures the projection basis is orthogonal, which improves numerical stability and approximates quantum-inspired rotations.

def low_rank_projection(x, proj, num_rotations=1, aggregate='mean'):
    """
    Multi-random rotation low-rank projection.
    
    Args:
        x: Input tensor [B, N, D]
        proj: nn.Linear or similar for low-rank mapping
        num_rotations: Number of independent random rotations (>=1)
        aggregate: 'mean' or 'concat' to combine projections

    Inspired by:
    "Randomized Unitary Transformations for Efficient Attention"
    (arXiv:2306.12418)
    """
    # Base low-rank projection
    out = proj(x)  # [B, N, low_rank]
    B, N, low_rank = out.shape

    if num_rotations <= 1:
        return out

    # Multiple random rotations
    rotated = []
    for _ in range(num_rotations):
        r = torch.randn(low_rank, low_rank, device=out.device)
        q, _ = torch.linalg.qr(r)  # Haar-like orthogonal
        rotated.append(out @ q)

    if aggregate == 'mean':
        return torch.stack(rotated, dim=0).mean(dim=0)  # [B, N, low_rank]
    elif aggregate == 'concat':
        return torch.cat(rotated, dim=-1)  # [B, N, low_rank * num_rotations]
    else:
        raise ValueError("aggregate must be 'mean' or 'concat'")
    


#inspired by: 
#“Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention” (Katharopoulos et al., 2020)
#https://arxiv.org/abs/2006.16236
#Introduced linear / kernelized attention that avoids forming the full N×N matrix.
#Block processing to keep computation cache‑friendly and avoid large attention matrices.

#Top‑k Attention and Memory Compression
#“Routing Transformers” (Roy et al., 2021)
#https://arxiv.org/abs/2003.05997
#Uses top‑k selection of attention scores to reduce computation.
#Adopt a quantum-inspired top‑k collapse, which is conceptually similar to their sparse routing, but framed as a “measurement” step.

#Additional Influence for Quantum-Inspired Random Rotations
#“Randomized Unitary Transformations for Efficient Attention” (2023)
#https://arxiv.org/pdf/2306.12418
#Provides the multi-random rotation trick we’ve integrated into our kernel to better approximate full attention with low rank.



def fused_attention_topk(q, k, topk_ratio=0.2, block_size=64):
    """
    Fused CPU kernel for attention:
    - Supports q:[B,N,Dq], k:[B,N,Dk] with Dq ≠ Dk
    - Computes Q @ K^T and keeps top-k per query
    """
    B, N, Dq = q.shape
    Dk = k.shape[-1]
    kT = k.transpose(-2, -1)  # [B, Dk, N]
    topk = max(1, int(N * topk_ratio))

    outputs = []
    indices = []

    for start in range(0, N, block_size):
        end = min(start + block_size, N)
        block_q = q[:, start:end, :]  # [B, bs, Dq]

        # Handle dimension mismatch with projection
        if Dq != Dk:
            # Project q to match k dimension using an inner product trick
            if Dq > Dk:
                # Truncate Q to Dk
                block_q_proj = block_q[:, :, :Dk]
            else:
                # Pad Q with zeros to Dk
                pad_size = Dk - Dq
                pad = torch.zeros(B, block_q.shape[1], pad_size, device=block_q.device)
                block_q_proj = torch.cat([block_q, pad], dim=-1)
        else:
            block_q_proj = block_q

        # MatMul -> [B, bs, N]
        block_scores = torch.bmm(block_q_proj, kT) / math.sqrt(min(Dq, Dk))

        # Softmax in block
        block_probs = torch.softmax(block_scores, dim=-1)

        # Quantum-inspired top-k (probabilistic collapse)
        block_top_probs, block_top_idx = torch.topk(block_probs, topk, dim=-1)

        outputs.append(block_top_probs)
        indices.append(block_top_idx)

    return torch.cat(outputs, dim=1), torch.cat(indices, dim=1)




#“Tensor Networks for Machine Learning” (Cichocki et al., 2017)
#https://arxiv.org/abs/1609.00893

#Introduces tensor contraction as a way to represent high-dimensional quantum states efficiently.

#We mimic this by contracting top‑k attention weights with low-rank value embeddings, effectively compressing N×N attention to N×k×low_rank.

#Tensorized Transformers / TT-Decomposition
#“Tensorized Transformers” (Ma et al., 2021)
#https://arxiv.org/abs/2103.15375
#Demonstrates that transformer layers can be represented using tensor trains (TT) or tensor networks to reduce memory footprint.
#Our v_low × top_probs contraction is inspired by TT-style low-rank factorization.

#Quantum-Inspired Tensor Contraction for Attention
#“Quantum Tensor Network Transformer” (Zhang et al., 2022)
#https://arxiv.org/abs/2202.07044
#Uses quantum tensor network methods for attention approximation.
#Supports our idea of treating top‑k indices as a “measured subspace” and contracting values within that space.

def tensor_network_contract(v_low, top_idx, top_probs):
    """
    Tensor Network Contraction for Quantum-Inspired Attention
    Dynamically handles arbitrary low-rank dimensions.
    """
    B, N, actual_rank = v_low.shape  # Use actual last dimension

    # Compute a valid factorization for tensor-train
    r1 = int(math.floor(math.sqrt(actual_rank)))
    while actual_rank % r1 != 0 and r1 > 1:
        r1 -= 1
    r2 = actual_rank // r1

    # Factorize into rank-2 tensor [B, N, r1, r2]
    v_tensor = v_low.view(B, N, r1, r2)

    k = top_idx.shape[-1]
    top_v = torch.gather(
        v_tensor.unsqueeze(1).expand(B, N, N, r1, r2),
        2,
        top_idx.unsqueeze(-1).unsqueeze(-1).expand(B, N, k, r1, r2)
    )

    # Contract with top-k probabilities
    context_tensor = (top_probs.unsqueeze(-1).unsqueeze(-1) * top_v).sum(dim=2)
    return context_tensor.view(B, N, actual_rank)