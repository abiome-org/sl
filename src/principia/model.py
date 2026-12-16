"""Principia v1: Bidirectional looped encoder with Distributional J-FFN, Block AttnRes, and DOS."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from principia.corpus import D_INTR, D_READ, N_BGS, N_GENES, SLOT_META

N_INTR_TOKENS = N_GENES                    # 8
N_OBS_TOKENS = N_GENES * N_BGS             # 256
N_SCENE_TOKENS = N_INTR_TOKENS + N_OBS_TOKENS  # 264


@dataclass
class PrincipiaConfig:
    d_model: int = 640
    n_heads: int = 10
    n_core_layers: int = 2
    max_passes: int = 8
    n_registers: int = 16
    ffn_mult: float = 2.5
    jepa_z_dim: int = 320
    use_jffn: bool = True
    stochastic_jffn: bool = False
    use_attnres: bool = True
    rld_clip: float = 2.0
    dropout: float = 0.0

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def h_swiglu(self) -> int:
        return int(round(self.d_model * self.ffn_mult / 64.0) * 64)

    @property
    def n_summary(self) -> int:
        return self.n_registers + 1

    @property
    def seq_len(self) -> int:
        return N_SCENE_TOKENS + self.n_summary


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(g) * u))


class BlockAttnRes(nn.Module):
    """Lightweight depth-attention residual blending current stream, Prelude H_0, and earlier pass sum."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.query = nn.Parameter(torch.zeros(d_model))

    def forward(self, sources: list[torch.Tensor]) -> torch.Tensor:
        # sources: list of S tensors each (B, L, D)
        stacked = torch.stack(sources, dim=0)  # (S, B, L, D)
        logits = torch.einsum("sbld,d->sbl", self.norm(stacked), self.query)  # (S, B, L)
        weights = torch.softmax(logits.float(), dim=0).to(stacked.dtype)
        return (weights.unsqueeze(-1) * stacked).sum(dim=0)


class RelationalAttention(nn.Module):
    """Bidirectional multi-head attention with QK-RMSNorm and pure equality biases (gene, bg, intrinsic)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.b_gene = nn.Parameter(torch.zeros(n_heads))
        self.b_bg = nn.Parameter(torch.zeros(n_heads))
        self.b_intr = nn.Parameter(torch.zeros(n_heads))
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        same_gene: torch.Tensor,
        same_bg: torch.Tensor,
        intr_link: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2))
        k = self.k_norm(k.view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2))
        v = v.view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2)

        bias = (
            self.b_gene.view(1, self.n_heads, 1, 1) * same_gene
            + self.b_bg.view(1, self.n_heads, 1, 1) * same_bg
            + self.b_intr.view(1, self.n_heads, 1, 1) * intr_link
        ).to(q.dtype)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq, dim)
        return self.proj(out)


class DistributionalJFFN(nn.Module):
    """JEPA predictive transition feed-forward outputting (mu, log_sigma) gated back with RLD clipping."""

    def __init__(self, d_model: int, z_dim: int, *, rld_clip: float = 2.0, stochastic: bool = False) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.rld_clip = rld_clip
        self.stochastic = stochastic
        h_jepa = 2 * d_model
        self.pred_in = nn.Linear(d_model, h_jepa)
        self.pred_out = nn.Linear(h_jepa, 2 * z_dim)
        self.gate = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(2 * z_dim, d_model, bias=False)
        # Initialize gate bias slightly negative so early passes stay close to identity dynamics
        nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, u_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.pred_out(F.silu(self.pred_in(u_norm)))
        mu, log_sigma = raw.chunk(2, dim=-1)
        log_sigma = torch.clamp(log_sigma, -6.0, 2.0)

        if self.stochastic and self.training:
            z = mu + torch.exp(log_sigma) * torch.randn_like(mu)
            feat = torch.cat([z, log_sigma], dim=-1)
        else:
            feat = torch.cat([mu, log_sigma], dim=-1)

        delta = torch.sigmoid(self.gate(u_norm)) * self.out_proj(feat)
        if self.rld_clip > 0.0:
            norm = delta.float().norm(dim=-1, keepdim=True).to(delta.dtype)
            scale = torch.clamp(self.rld_clip / (norm + 1e-6), max=1.0)
            delta = delta * scale
        return delta, mu, log_sigma


class PreludeLayer(nn.Module):
    def __init__(self, cfg: PrincipiaConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = RelationalAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.h_swiglu, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        same_gene: torch.Tensor,
        same_bg: torch.Tensor,
        intr_link: torch.Tensor,
    ) -> torch.Tensor:
        u = x + self.attn(self.norm1(x), same_gene, same_bg, intr_link)
        return u + self.ffn(self.norm2(u))


class CoreLayer(nn.Module):
    def __init__(self, cfg: PrincipiaConfig) -> None:
        super().__init__()
        self.use_attnres = cfg.use_attnres
        self.use_jffn = cfg.use_jffn
        self.rld_clip = cfg.rld_clip
        self.z_dim = cfg.jepa_z_dim

        if cfg.use_attnres:
            self.res1 = BlockAttnRes(cfg.d_model)
            self.res2 = BlockAttnRes(cfg.d_model)
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = RelationalAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm2 = RMSNorm(cfg.d_model)
        if cfg.use_jffn:
            self.ffn = DistributionalJFFN(
                cfg.d_model, cfg.jepa_z_dim, rld_clip=cfg.rld_clip, stochastic=cfg.stochastic_jffn
            )
        else:
            self.ffn = SwiGLU(cfg.d_model, cfg.h_swiglu, cfg.dropout)

    def forward(
        self,
        h: torch.Tensor,
        h0: torch.Tensor,
        h_prev: torch.Tensor,
        same_gene: torch.Tensor,
        same_bg: torch.Tensor,
        intr_link: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src1 = self.res1([h, h0, h_prev]) if self.use_attnres else h
        u = h + self.attn(self.norm1(src1), same_gene, same_bg, intr_link)
        src2 = self.res2([u, h0, h_prev]) if self.use_attnres else u
        u_norm = self.norm2(src2)
        if self.use_jffn:
            delta, mu, log_sigma = self.ffn(u_norm)
            return u + delta, mu, log_sigma
        delta = self.ffn(u_norm)
        if self.rld_clip > 0.0:
            norm = delta.float().norm(dim=-1, keepdim=True).to(delta.dtype)
            delta = delta * torch.clamp(self.rld_clip / (norm + 1e-6), max=1.0)
        zeros = torch.zeros((*h.shape[:2], self.z_dim), device=h.device, dtype=h.dtype)
        return u + delta, zeros, zeros


class SummaryCodaLayer(nn.Module):
    """Cross-attends the 17 summary tokens [16 REG, 1 QUERY] to all 281 scene tokens."""

    def __init__(self, cfg: PrincipiaConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.use_attnres = cfg.use_attnres
        self.q_norm_in = RMSNorm(cfg.d_model)
        self.kv_norm_in = RMSNorm(cfg.d_model)
        self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_kv = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.qk_qnorm = RMSNorm(self.d_head)
        self.qk_knorm = RMSNorm(self.d_head)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.h_swiglu, cfg.dropout)
        if cfg.use_attnres:
            self.final_res = BlockAttnRes(cfg.d_model)
        self.final_norm = RMSNorm(cfg.d_model)

    def forward(self, h_all: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        s_in = h_all[:, N_SCENE_TOKENS:, :]  # (B, 17, D)
        bsz, n_s, dim = s_in.shape
        seq = h_all.shape[1]

        q = self.qk_qnorm(self.w_q(self.q_norm_in(s_in)).view(bsz, n_s, self.n_heads, self.d_head).transpose(1, 2))
        k, v = self.w_kv(self.kv_norm_in(h_all)).chunk(2, dim=-1)
        k = self.qk_knorm(k.view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2))
        v = v.view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, n_s, dim)
        u = s_in + self.proj(attn_out)
        s_out = u + self.ffn(self.norm2(u))
        if self.use_attnres:
            s_out = self.final_res([s_out, s0])
        return self.final_norm(s_out)


class PrincipiaModel(nn.Module):
    """Full Principia v1 bidirectional looped encoder with Cumulative-Link readout and DOS halting."""

    def __init__(self, cfg: PrincipiaConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or PrincipiaConfig()
        d = self.cfg.d_model

        # Shared reading encoder phi(r_m): 14 -> 256 -> d
        self.phi = nn.Sequential(
            nn.Linear(D_READ, 256),
            nn.SiLU(),
            nn.Linear(256, d),
        )
        # Intrinsic molecular encoder psi: 1185 -> d -> d
        self.psi = nn.Sequential(
            nn.Linear(D_INTR, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.token_norm = RMSNorm(d)

        # 6 role embeddings: 0=q_intr, 1=w_intr, 2=q_target, 3=w_target, 4=q_ref, 5=w_ref
        self.role_emb = nn.Parameter(torch.randn(6, d) * 0.02)
        self.reg_emb = nn.Parameter(torch.randn(self.cfg.n_registers, d) * 0.02)
        self.query_emb = nn.Parameter(torch.randn(1, d) * 0.02)

        # Prelude (1x), Looped Core (2x weight-tied), Summary Coda (1x)
        self.prelude = PreludeLayer(self.cfg)
        self.core_layers = nn.ModuleList([CoreLayer(self.cfg) for _ in range(self.cfg.n_core_layers)])
        self.coda = SummaryCodaLayer(self.cfg)

        # Cumulative-Link Signed Epistasis Readout: s_k = -eps_hat, aux mag m_k
        self.read_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 2),
        )
        self.tau_buf = nn.Parameter(torch.tensor(-0.5))
        self.tau_gap = nn.Parameter(torch.tensor(0.5413))  # softplus(0.5413) ~= 1.0 -> tau_sl ~= +0.5

        # Deep Optimal Stopping (DOS) head: [mean(R_hat), q_hat, 8 scalar traj stats, 8 pass onehot] -> D_hat_k
        dos_in = 2 * d + 16
        self.dos_head = nn.Sequential(
            nn.Linear(dos_in, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

        # Stage-1 grounded scalar head & teacher-to-z projection (used in Stage 1, zero params needed at inference)
        self.scalar_head = nn.Sequential(
            nn.Linear(d + 10, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.teacher_proj = nn.Linear(d, self.cfg.jepa_z_dim, bias=False)
        nn.init.orthogonal_(self.teacher_proj.weight)
        self.teacher_proj.weight.requires_grad_(False)

        # Static constant buffers for scene layout & relational equality masks
        self._register_static_buffers()

    def _register_static_buffers(self) -> None:
        self.register_buffer("slot_meta", torch.from_numpy(SLOT_META), persistent=False)  # (13, 10)
        self.register_buffer("unobs_reading", torch.zeros(1, 1, 1, D_READ), persistent=False)

        seq = self.cfg.seq_len
        gene_idx = torch.full((seq,), -1, dtype=torch.long)
        bg_idx = torch.full((seq,), -1, dtype=torch.long)
        # Intrinsic tokens [0..7]
        for g in range(N_GENES):
            gene_idx[g] = g
            bg_idx[g] = 0
        # Observation tokens [8..263] = g * 32 + c
        for g in range(N_GENES):
            for c in range(N_BGS):
                pos = N_INTR_TOKENS + g * N_BGS + c
                gene_idx[pos] = g
                bg_idx[pos] = 1 + c
        # Query token at end
        gene_idx[-1] = -2
        bg_idx[-1] = -2

        g_i, g_j = gene_idx[:, None], gene_idx[None, :]
        b_i, b_j = bg_idx[:, None], bg_idx[None, :]
        same_gene = ((g_i == g_j) & (g_i >= 0)).float().view(1, 1, seq, seq)
        same_bg = ((b_i == b_j) & (b_i >= 0)).float().view(1, 1, seq, seq)
        intr_link = ((b_j == 0) & (g_i == g_j) & (g_i >= 0)).float().view(1, 1, seq, seq)

        self.register_buffer("same_gene_mask", same_gene, persistent=False)
        self.register_buffer("same_bg_mask", same_bg, persistent=False)
        self.register_buffer("intr_link_mask", intr_link, persistent=False)

        # Precompute role index vector for the 256 observation tokens
        obs_roles = torch.zeros((N_GENES, N_BGS), dtype=torch.long)
        obs_roles[:2, 0] = 2   # query target
        obs_roles[2:, 0] = 3   # wing target
        obs_roles[:2, 1:] = 4  # query reference
        obs_roles[2:, 1:] = 5  # wing reference
        self.register_buffer("obs_role_idx", obs_roles, persistent=False)

        intr_roles = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.long)
        self.register_buffer("intr_role_idx", intr_roles, persistent=False)

    @property
    def thresholds(self) -> tuple[torch.Tensor, torch.Tensor]:
        tau_b = self.tau_buf
        tau_s = tau_b + F.softplus(self.tau_gap)
        return tau_b, tau_s

    def encode_scene(
        self,
        intr: torch.Tensor,  # (B, 8, 1185)
        val: torch.Tensor,   # (B, 8, 32, 13)
        dev: torch.Tensor,   # (B, 8, 32, 13)
        obs: torch.Tensor,   # (B, 8, 32, 13) bool
    ) -> torch.Tensor:
        """Encode observed readings sparsely via phi(r_m) and intrinsic vectors via psi into (B, 281, D)."""
        bsz = intr.shape[0]
        dt = self.role_emb.dtype

        # Sparse gather over observed (b, g, c, slot) entries only (~7x lower activation memory & compute).
        nz = obs.nonzero(as_tuple=False)  # (N_obs, 4)
        obs_sum = torch.zeros((bsz * N_OBS_TOKENS, self.cfg.d_model), device=intr.device, dtype=dt)
        if nz.numel() > 0:
            nb, ng, nc, ns = nz[:, 0], nz[:, 1], nz[:, 2], nz[:, 3]
            v_o = val[nb, ng, nc, ns].to(dt)
            d_o = dev[nb, ng, nc, ns].to(dt)
            ext_o = (d_o.abs() > 1.65).to(dt)
            ones_o = torch.ones_like(v_o)
            meta_o = self.slot_meta[ns].to(dt)  # (N_obs, 10)
            r_o = torch.cat(
                [
                    v_o.unsqueeze(-1),
                    d_o.unsqueeze(-1),
                    ones_o.unsqueeze(-1),
                    meta_o[:, 0:1],
                    ext_o.unsqueeze(-1),
                    meta_o[:, 1:],
                ],
                dim=-1,
            )  # (N_obs, 14)
            emb_o = self.phi(r_o).to(dt)
            flat_pos = nb * N_OBS_TOKENS + ng * N_BGS + nc
            obs_sum.index_add_(0, flat_pos, emb_o)

        obs_sum = obs_sum.view(bsz, N_GENES, N_BGS, self.cfg.d_model)
        any_obs = obs.any(dim=3, keepdim=True)  # (B, 8, 32, 1)
        unobs_tok = self.phi(self.unobs_reading.to(dt)).to(dt)  # (1, 1, 1, D)
        obs_tok = torch.where(any_obs, obs_sum, unobs_tok)
        obs_tok = self.token_norm(obs_tok + self.role_emb[self.obs_role_idx].unsqueeze(0))
        obs_tok = obs_tok.view(bsz, N_OBS_TOKENS, self.cfg.d_model)

        # Intrinsic tokens [0..7]
        intr_tok = self.token_norm(self.psi(intr.to(dt)).to(dt) + self.role_emb[self.intr_role_idx].unsqueeze(0))

        # Registers + Query
        regs = self.reg_emb.unsqueeze(0).expand(bsz, -1, -1)
        qry = self.query_emb.unsqueeze(0).expand(bsz, -1, -1)
        return torch.cat([intr_tok, obs_tok, regs, qry], dim=1)

    def _run_one_pass(
        self, h: torch.Tensor, h0: torch.Tensor, h_prev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_k = log_sig_k = None
        for layer in self.core_layers:
            h, mu_k, log_sig_k = layer(
                h, h0, h_prev, self.same_gene_mask, self.same_bg_mask, self.intr_link_mask
            )
        return h, mu_k, log_sig_k

    def run_core(
        self,
        intr: torch.Tensor,
        val: torch.Tensor,
        dev: torch.Tensor,
        obs: torch.Tensor,
        *,
        n_passes: int | None = None,
        return_all_passes: bool = True,
        grad_checkpoint: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run Encoders + Prelude + k passes of Looped Core (no Coda/Readout). Used by EMA Teacher too."""
        k_max = n_passes if n_passes is not None else self.cfg.max_passes
        x = self.encode_scene(intr, val, dev, obs)
        h0 = self.prelude(x, self.same_gene_mask, self.same_bg_mask, self.intr_link_mask)

        h = h0
        pass_sum = h0
        h_list, mu_list, log_sig_list = [], [], []
        use_ckpt = grad_checkpoint and self.training and torch.is_grad_enabled() and k_max > 1

        for k in range(k_max):
            h_prev = pass_sum / float(k + 1)
            if use_ckpt:
                h, mu_k, log_sig_k = checkpoint(self._run_one_pass, h, h0, h_prev, use_reentrant=False)
            else:
                h, mu_k, log_sig_k = self._run_one_pass(h, h0, h_prev)
            pass_sum = pass_sum + h
            if return_all_passes or k == k_max - 1:
                h_list.append(h)
                mu_list.append(mu_k)
                log_sig_list.append(log_sig_k)

        return {
            "h0": h0,
            "h_passes": torch.stack(h_list, dim=1),            # (B, K, 281, D)
            "mu_passes": torch.stack(mu_list, dim=1),          # (B, K, 281, Z)
            "log_sigma_passes": torch.stack(log_sig_list, dim=1),  # (B, K, 281, Z)
        }

    def _build_dos_features(
        self,
        r_mean: torch.Tensor,       # (B, D)
        q_hat: torch.Tensor,        # (B, D)
        s_k: torch.Tensor,          # (B,)
        prev_s: torch.Tensor,       # (B,)
        min_s: torch.Tensor,        # (B,)
        max_s: torch.Tensor,        # (B,)
        log_sig_k: torch.Tensor,    # (B, 281, Z)
        h_step_norm: torch.Tensor,  # (B,)
        s_step_norm: torch.Tensor,  # (B,)
        pass_idx: int,
    ) -> torch.Tensor:
        bsz = r_mean.shape[0]
        dt = r_mean.dtype
        dev_t = r_mean.device
        ls_mean = log_sig_k.float().mean(dim=(1, 2)).to(dt)
        ls_std = log_sig_k.float().std(dim=(1, 2)).to(dt)
        scalars = torch.stack(
            [s_k, s_k - prev_s, min_s, max_s, ls_mean, ls_std, h_step_norm, s_step_norm], dim=-1
        )  # (B, 8)
        oh = torch.zeros((bsz, 8), device=dev_t, dtype=dt)
        oh[:, min(pass_idx, 7)] = 1.0
        return torch.cat([r_mean, q_hat, scalars, oh], dim=-1)  # (B, 2D + 16)

    def forward_all_passes(
        self,
        intr: torch.Tensor,
        val: torch.Tensor,
        dev: torch.Tensor,
        obs: torch.Tensor,
        *,
        n_passes: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run all passes 1..K and compute Coda readout + DOS features at every pass."""
        core = self.run_core(intr, val, dev, obs, n_passes=n_passes, return_all_passes=True)
        h0 = core["h0"]
        s0 = h0[:, N_SCENE_TOKENS:, :]
        h_passes = core["h_passes"]               # (B, K, 281, D)
        log_sig_passes = core["log_sigma_passes"] # (B, K, 281, Z)
        k_max = h_passes.shape[1]

        s_list, m_list, r_list, dos_feat_list = [], [], [], []
        prev_h = h0
        prev_s_tok = s0
        prev_score = None
        min_score = None
        max_score = None

        for k in range(k_max):
            hk = h_passes[:, k]
            sk_tok = self.coda(hk, s0)  # (B, 17, D)
            rk = sk_tok[:, : self.cfg.n_registers, :]
            qk = sk_tok[:, -1, :]
            out_pair = self.read_head(qk)
            score_k = out_pair[:, 0]
            mag_k = out_pair[:, 1]

            if prev_score is None:
                prev_score = score_k.detach()
                min_score = score_k.detach()
                max_score = score_k.detach()
            else:
                min_score = torch.minimum(min_score, score_k.detach())
                max_score = torch.maximum(max_score, score_k.detach())

            h_norm = (hk - prev_h).float().norm(dim=-1).mean(dim=-1).to(score_k.dtype)
            s_norm = (sk_tok - prev_s_tok).float().norm(dim=-1).mean(dim=-1).to(score_k.dtype)
            z_k = self._build_dos_features(
                rk.mean(dim=1), qk, score_k, prev_score, min_score, max_score,
                log_sig_passes[:, k], h_norm, s_norm, k
            )
            prev_h = hk
            prev_s_tok = sk_tok
            prev_score = score_k.detach()

            s_list.append(score_k)
            m_list.append(mag_k)
            r_list.append(rk)
            dos_feat_list.append(z_k)

        core["scores"] = torch.stack(s_list, dim=1)          # (B, K)
        core["mags"] = torch.stack(m_list, dim=1)            # (B, K)
        core["reg_hat"] = torch.stack(r_list, dim=1)         # (B, K, 16, D)
        core["dos_feats"] = torch.stack(dos_feat_list, dim=1)  # (B, K, 2D + 16)
        return core

    @torch.no_grad()
    def predict_dynamic(
        self,
        intr: torch.Tensor,
        val: torch.Tensor,
        dev: torch.Tensor,
        obs: torch.Tensor,
        *,
        use_dos: bool = True,
        n_passes: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Test-time inference returning (final_score[B], exit_pass[B]) with optional DOS early exit."""
        k_max = n_passes if n_passes is not None else self.cfg.max_passes
        bsz = intr.shape[0]
        device = intr.device

        x = self.encode_scene(intr, val, dev, obs)
        h0 = self.prelude(x, self.same_gene_mask, self.same_bg_mask, self.intr_link_mask)
        s0 = h0[:, N_SCENE_TOKENS:, :]

        h = h0
        pass_sum = h0
        prev_h = h0
        prev_s_tok = s0
        prev_score = None
        min_score = None
        max_score = None

        final_scores = torch.zeros(bsz, device=device, dtype=torch.float32)
        exit_passes = torch.full((bsz,), k_max, device=device, dtype=torch.long)
        active = torch.ones(bsz, device=device, dtype=torch.bool)

        for k in range(k_max):
            h_prev = pass_sum / float(k + 1)
            h, _, log_sig_k = self._run_one_pass(h, h0, h_prev)
            pass_sum = pass_sum + h
            sk_tok = self.coda(h, s0)
            rk = sk_tok[:, : self.cfg.n_registers, :]
            qk = sk_tok[:, -1, :]
            score_k = self.read_head(qk)[:, 0].float()

            if prev_score is None:
                prev_score = score_k
                min_score = score_k
                max_score = score_k
            else:
                min_score = torch.minimum(min_score, score_k)
                max_score = torch.maximum(max_score, score_k)

            if use_dos and k < k_max - 1:
                h_norm = (h - prev_h).float().norm(dim=-1).mean(dim=-1).to(rk.dtype)
                s_norm = (sk_tok - prev_s_tok).float().norm(dim=-1).mean(dim=-1).to(rk.dtype)
                z_k = self._build_dos_features(
                    rk.mean(dim=1), qk, score_k.to(rk.dtype), prev_score.to(rk.dtype),
                    min_score.to(rk.dtype), max_score.to(rk.dtype), log_sig_k, h_norm, s_norm, k
                )
                d_hat = self.dos_head(z_k).squeeze(-1).float()
                halt_now = active & (d_hat <= 0.0)
                if halt_now.any():
                    final_scores = torch.where(halt_now, score_k, final_scores)
                    exit_passes = torch.where(halt_now, torch.full_like(exit_passes, k + 1), exit_passes)
                    active = active & (~halt_now)
                if not active.any():
                    break
            elif k == k_max - 1:
                final_scores = torch.where(active, score_k, final_scores)
                exit_passes = torch.where(active, torch.full_like(exit_passes, k + 1), exit_passes)

            prev_h = h
            prev_s_tok = sk_tok
            prev_score = score_k

        return final_scores, exit_passes

    def count_inference_params(self) -> dict[str, int]:
        """Count exact test-time parameters (excluding training-only scalar_head & teacher_proj)."""
        enc = sum(p.numel() for m in (self.phi, self.psi, self.token_norm) for p in m.parameters())
        enc += self.role_emb.numel() + self.reg_emb.numel() + self.query_emb.numel()
        pre = sum(p.numel() for p in self.prelude.parameters())
        core = sum(p.numel() for p in self.core_layers.parameters())
        coda = sum(p.numel() for p in self.coda.parameters())
        read = sum(p.numel() for p in self.read_head.parameters()) + self.tau_buf.numel() + self.tau_gap.numel()
        dos = sum(p.numel() for p in self.dos_head.parameters())
        total = enc + pre + core + coda + read + dos
        return {
            "encoders": enc,
            "prelude": pre,
            "core": core,
            "coda": coda,
            "readout": read,
            "dos": dos,
            "total": total,
        }
