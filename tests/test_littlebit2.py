"""CPU unit tests for TinyBit (LittleBit-2 + Teacher Distillation QAT)."""

import copy
import unittest

import torch
import torch.nn as nn

from tinybit import (
    DistillationConfig,
    LittleBitLinear,
    QATDistillationTrainer,
    binarize,
    compute_rank_for_bpw,
    convert_model_to_littlebit,
    dual_svid_init,
    joint_itq,
    model_memory_report,
    pack_binary,
    suggest_mixed_bpw,
    unpack_binary,
)
from tinybit.convert import pack_model


class TinyCausalLM(nn.Module):
    """Minimal causal language model for fast CPU end-to-end QAT + KD testing."""

    def __init__(self, vocab_size: int = 64, d_model: int = 64, d_ff: int = 128):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_ff),
                    nn.GELU(),
                    nn.Linear(d_ff, d_model),
                )
                for _ in range(2)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor):
        x = self.embed_tokens(input_ids)
        for blk in self.layers:
            x = x + blk(x)
        return self.lm_head(self.norm(x))


class TestLittleBit2(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_joint_itq_orthogonality_and_invariance(self):
        u_hat = torch.randn(64, 16)
        v_hat = torch.randn(48, 16)
        u_rot, v_rot, R = joint_itq(u_hat, v_hat, num_iters=25, seed=7)

        # R must be orthogonal: R^T R == I
        eye = torch.eye(16)
        self.assertTrue(torch.allclose(R.T @ R, eye, atol=1e-4))

        # Rotational invariance: (U R)(V R)^T == U V^T
        orig_prod = u_hat @ v_hat.T
        rot_prod = u_rot @ v_rot.T
        self.assertTrue(torch.allclose(orig_prod, rot_prod, atol=1e-4))

    def test_joint_itq_improves_over_plain_svd_on_spiky_weights(self):
        # Create a realistic LLM-like weight matrix with strong spectral decay + outliers
        d_out, d_in, r = 128, 128, 16
        u = torch.randn(d_out, r)
        v = torch.randn(d_in, r)
        # Inject axis-aligned spikes (high coherence), the exact failure mode LittleBit-2 solves
        u[:4, :4] *= 8.0
        v[:4, :4] *= 8.0
        s = torch.linspace(10.0, 0.5, r)
        w = (u * s) @ v.T + 0.05 * torch.randn(d_out, d_in)

        lin = nn.Linear(d_in, d_out, bias=False)
        lin.weight.data.copy_(w)

        lb_v1 = LittleBitLinear.from_linear(lin, rank=r, use_itq=False, refine_scales_iters=3)
        lb_v2 = LittleBitLinear.from_linear(lin, rank=r, use_itq=True, itq_iters=30, refine_scales_iters=3)

        err_v1 = (w - lb_v1.reconstruct_weight()).norm() / w.norm()
        err_v2 = (w - lb_v2.reconstruct_weight()).norm() / w.norm()
        self.assertLess(
            err_v2.item(),
            err_v1.item(),
            f"Expected LittleBit-2 (Joint-ITQ) error {err_v2:.4f} < LittleBit-v1 error {err_v1:.4f}",
        )

    def test_pack_unpack_binary_roundtrip(self):
        # Odd shape (not divisible by 8) to test padding logic
        x = torch.randn(17, 13)
        signs = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
        packed, shape = pack_binary(signs)
        unpacked = unpack_binary(packed, shape, dtype=signs.dtype)
        self.assertEqual(shape, (17, 13))
        self.assertTrue(torch.equal(signs, unpacked))

    def test_littlebit_linear_pack_matches_forward_and_saves_memory(self):
        lin = nn.Linear(256, 256, bias=True)
        lb = LittleBitLinear.from_linear(lin, target_bpw=0.5, use_itq=True)
        x = torch.randn(4, 256)

        with torch.no_grad():
            y_unpacked = lb(x)

        fp16_bytes = lin.weight.numel() * 2 + lin.bias.numel() * 2
        packed_bytes = lb.packed_size_bytes()
        self.assertLess(packed_bytes, fp16_bytes / 10)

        lb.pack(scale_dtype=torch.float32)
        self.assertTrue(lb.is_packed)
        self.assertIsNone(lb.u_latent)
        self.assertIsNone(lb.v_latent)

        with torch.no_grad():
            y_packed = lb(x)
        self.assertTrue(torch.allclose(y_unpacked, y_packed, atol=1e-5))

    def test_smoothsign_gradient_flow(self):
        lin = nn.Linear(64, 64, bias=True)
        lb = LittleBitLinear.from_linear(lin, rank=8, use_itq=True, binarize_method="smooth")
        x = torch.randn(4, 64)
        y = lb(x)
        y.pow(2).mean().backward()

        for name, param in [
            ("u_latent", lb.u_latent),
            ("v_latent", lb.v_latent),
            ("h", lb.h),
            ("g", lb.g),
            ("l", lb.l),
        ]:
            self.assertIsNotNone(param.grad, f"Missing grad for {name}")
            self.assertGreater(param.grad.abs().sum().item(), 0.0, f"Zero grad for {name}")

    def test_convert_mixed_bpw_and_teacher_distillation_end_to_end(self):
        teacher = TinyCausalLM(vocab_size=64, d_model=64, d_ff=128)
        student = copy.deepcopy(teacher)

        report = convert_model_to_littlebit(
            student,
            target_bpw=0.5,
            use_itq=True,
            itq_iters=15,
            include_scale_overhead=False,
        )
        self.assertEqual(len(report.layers), 4)
        self.assertIn("LittleBit-2", report.summary())

        # Verify mixed-BPW suggestion returns an entry per converted layer
        mixed = suggest_mixed_bpw(report, target_avg_bpw=0.5, min_bpw=0.2, max_bpw=1.0)
        self.assertEqual(len(mixed), 4)

        # Synthetic batches for quick teacher-student distillation test
        batches = [
            {"input_ids": torch.randint(0, 64, (4, 16))}
            for _ in range(15)
        ]

        trainer = QATDistillationTrainer(
            student=student,
            teacher=teacher,
            config=DistillationConfig(
                lr_latent=5e-3,
                lr_scale=1e-2,
                max_steps=15,
                log_every=0,
                use_amp=False,
            ),
        )
        history = trainer.train(batches)
        self.assertEqual(len(history), 15)
        self.assertLess(
            history[-1]["loss"],
            history[0]["loss"],
            f"Expected distillation loss to decrease: {history[0]['loss']:.4f} -> {history[-1]['loss']:.4f}",
        )

        # Pack the trained student and verify memory report
        n_packed = pack_model(student)
        self.assertEqual(n_packed, 4)
        mem = model_memory_report(student)
        self.assertGreater(mem["total_packed_mb"], 0.0)

        # Verify bit-exact packed state_dict round-trip into a fresh skeleton
        from tinybit import (
            edit_latent_scales,
            flip_packed_bits,
            inspect_layer_scales,
            load_packed_littlebit_state_dict,
            profile_activations,
            repetition_score,
        )

        fresh = TinyCausalLM(vocab_size=64, d_model=64, d_ff=128)
        n_restored = load_packed_littlebit_state_dict(fresh, student.state_dict())
        self.assertEqual(n_restored, 4)

        sample = torch.randint(0, 64, (2, 12))
        student.eval()
        fresh.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(student(sample), fresh(sample), atol=1e-5))

        # Verify surgeon inspection + surgical latent edit + bit flip
        scale_rows = inspect_layer_scales(fresh)
        self.assertEqual(len(scale_rows), 4)
        act_rows = profile_activations(fresh, sample)
        self.assertEqual(len(act_rows), 4)

        target_layer = scale_rows[0]["name"]
        edit_latent_scales(fresh, target_layer, [0], multiplier=0.0)
        flip_packed_bits(fresh, target_layer, factor="u", coords=[(0, 0)])
        self.assertGreater(repetition_score([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], ngram=4), 0.5)

    def test_hessian_littlebit2_arbx_beats_vanilla_on_output_error(self):
        from tinybit.hessian_repair import hessian_littlebit2_init

        torch.manual_seed(123)
        d_out, d_in, r = 64, 64, 12
        # Correlated / anisotropic input activations (like real transformer hidden states!)
        basis = torch.randn(d_in, 16)
        X = torch.randn(256, 16) @ basis.T + 0.05 * torch.randn(256, d_in)
        H = (X.T @ X) / X.shape[0]
        W = torch.randn(d_out, d_in)

        # Vanilla LittleBit-2 (ignores X covariance)
        lin = nn.Linear(d_in, d_out, bias=False)
        lin.weight.data.copy_(W)
        lb_van = LittleBitLinear.from_linear(lin, rank=r, use_itq=True, itq_iters=20)
        w_van = lb_van.reconstruct_weight()
        err_van = ((X @ W.T) - (X @ w_van.T)).norm() / (X @ W.T).norm()

        # Hessian-LittleBit-2 + ARB-X (Cholesky whitening + Joint-ITQ + bit-flipping)
        u_sh, v_sh, h_v, g_v, l_v, _, _ = hessian_littlebit2_init(
            W, H, rank=r, use_itq=True, itq_iters=20, arb_iters=4, flip_u_signs=True
        )
        u_s = torch.where(u_sh >= 0, torch.ones_like(u_sh), -torch.ones_like(u_sh))
        v_s = torch.where(v_sh >= 0, torch.ones_like(v_sh), -torch.ones_like(v_sh))
        w_hes = (u_s * h_v.unsqueeze(1) * l_v.unsqueeze(0)) @ (v_s * g_v.unsqueeze(1)).T
        err_hes = ((X @ W.T) - (X @ w_hes.T)).norm() / (X @ W.T).norm()

        self.assertLess(
            err_hes.item(),
            err_van.item(),
            f"Expected Hessian-LB2+ARB-X output err {err_hes:.4f} < Vanilla LB2 {err_van:.4f}",
        )


if __name__ == "__main__":
    unittest.main()
