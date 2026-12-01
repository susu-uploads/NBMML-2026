"""Воспроизводимые эксперименты к заданиям 1, 2 и 6. Запуск: python experiment.py."""

import csv
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from vae_source import VAE1D, data_raw, vae_loss

ROOT = Path(__file__).resolve().parent
SEEDS = [42, 43, 44, 45, 46]
VARIANTS = ["baseline", "clipping", "annealing", "tanh", "bounded"]
LABELS = {"baseline": "Исходный", "clipping": "Клиппинг", "annealing": "KL warm-up",
          "tanh": "Tanh", "bounded": "Ограничение logvar"}


def model_for(variant):
    model = VAE1D()
    if variant == "tanh":
        for layers in (model.encoder, model.decoder):
            for i, layer in enumerate(layers):
                if isinstance(layer, nn.ReLU):
                    layers[i] = nn.Tanh()
    return model


def forward(model, x, variant, eps=None):
    mu, logvar = model.encode(x)
    if variant == "bounded":
        logvar = logvar.clamp(-12.0, 12.0)
    if eps is None:
        eps = torch.randn_like(mu)
    return model.decode(mu + eps * (0.5 * logvar).exp()), mu, logvar


def terms(recon, x, mu, logvar):
    mse = (recon - x).square().sum()
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum()
    return mse, kl


def grad_norm(model):
    return torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]).norm()


def evaluate(model, x, variant):
    model.eval()
    with torch.no_grad():
        generator = torch.Generator().manual_seed(2026)
        expanded = x.repeat(128, 1)
        eps = torch.randn((len(expanded), 2), generator=generator)
        recon, mu, logvar = forward(model, expanded, variant, eps)
        mse, kl = terms(recon, expanded, mu, logvar)
        z = torch.randn((2000, 2), generator=generator)
        generated = model.decode(z).flatten().numpy()
        reconstructed = model.decode(model.encode(x)[0]).flatten().numpy()
    model.train()
    return {"eval_mse": float(mse / len(expanded)), "eval_kl": float(kl / len(expanded)),
            "generated_mean": float(generated.mean()), "generated_std": float(generated.std(ddof=1)),
            "generated": generated, "reconstructed": reconstructed}


def train(variant, seed, epochs, lr, stress_bias=None):
    torch.manual_seed(seed)
    model = model_for(variant)
    if stress_bias is not None:
        with torch.no_grad():
            model.fc_logvar.bias.fill_(stress_bias)
    x = torch.tensor((data_raw - data_raw.min()) / np.ptp(data_raw)).reshape(-1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    clipped_steps = 0
    max_grad = 0.0
    max_post_grad = 0.0
    status = "ok"
    failure_epoch = None
    step_count = 0
    for epoch in range(1, epochs + 1):
        beta = min(1.0, epoch / 100.0) if variant == "annealing" else 1.0
        order = torch.randperm(len(x))
        total_mse = total_kl = total_loss = 0.0
        for indices in order.split(16):
            batch = x[indices]
            optimizer.zero_grad(set_to_none=True)
            recon, mu, logvar = forward(model, batch, variant)
            mse, kl = terms(recon, batch, mu, logvar)
            loss = mse + beta * kl
            if not torch.isfinite(loss):
                status, failure_epoch = "nonfinite_loss", epoch
                break
            loss.backward()
            norm = grad_norm(model)
            if not torch.isfinite(norm):
                status, failure_epoch = "nonfinite_gradient", epoch
                break
            max_grad = max(max_grad, norm.item())
            if variant == "clipping":
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                clipped_steps += int(norm > 1.0)
            max_post_grad = max(max_post_grad, grad_norm(model).item())
            optimizer.step()
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                status, failure_epoch = "nonfinite_parameters", epoch
                break
            total_mse += mse.item()
            total_kl += kl.item()
            total_loss += loss.item()
            step_count += 1
        if status != "ok":
            break
        history.append({"epoch": epoch, "loss": total_loss / len(x), "mse": total_mse / len(x),
                        "kl": total_kl / len(x), "beta": beta})
    result = {"variant": variant, "seed": seed, "epochs": epochs, "lr": lr,
              "stress_bias": stress_bias, "status": status, "failure_epoch": failure_epoch,
              "completed_epochs": len(history), "steps": step_count, "max_grad": max_grad,
              "max_post_grad": max_post_grad, "clipped_steps": clipped_steps}
    if status == "ok":
        ev = evaluate(model, x, variant)
        result.update({k: v for k, v in ev.items() if isinstance(v, float)})
        result["eval_total"] = result["eval_mse"] + result["eval_kl"]
        if seed == 42 and stress_bias is None and lr == 1e-3 and epochs == 2000:
            np.savez(ROOT / ".report" / f"{variant}_outputs.npz", **{k: v for k, v in ev.items() if isinstance(v, np.ndarray)})
    return result, history


def self_check():
    torch.manual_seed(0)
    x = torch.rand(8, 1)
    model = model_for("baseline")
    recon, mu, logvar = forward(model, x, "baseline")
    mse, kl = terms(recon, x, mu, logvar)
    assert torch.allclose(mse + kl, vae_loss(recon, x, mu, logvar))
    zero = torch.zeros(8, 2)
    assert terms(x, x, zero, zero)[1].item() == 0
    for p in model.parameters():
        p.grad = torch.ones_like(p) * 100
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    assert grad_norm(model) <= 1.00001
    assert torch.isinf(torch.tensor(100.0).exp())
    with torch.no_grad():
        model.fc_logvar.bias.fill_(100.0)
    recon, mu, logvar = forward(model, x, "bounded")
    assert all(torch.isfinite(t).all() for t in (recon, mu, logvar))
    assert all(torch.isfinite(t).all() for t in terms(recon, x, mu, logvar))


def diagnostics():
    """Один проход до обучения: меняется только масштаб входа."""
    torch.manual_seed(42)
    model = VAE1D()
    records = {}
    for label, data in [("normalized", (data_raw - data_raw.min()) / np.ptp(data_raw)),
                        ("raw", data_raw)]:
        torch.manual_seed(2026)
        model.zero_grad()
        x = torch.tensor(data).reshape(-1, 1)
        recon, mu, logvar = forward(model, x, "baseline")
        mse, kl = terms(recon, x, mu, logvar)
        (mse + kl).backward()
        norm = grad_norm(model).item()
        records[label] = {"mse_sum": mse.item(), "kl_sum": kl.item(),
                          "gradient_norm": norm if np.isfinite(norm) else "inf",
                          "max_logvar": logvar.max().item()}
    # Контрольная сумма файла, из которого выделен vae_source.py.
    records["source_sha256"] = "828aa01e0b571726b3ebef5ab6df658c93cb5717956d3b026841c534a6f7390a"
    records["parameter_count"] = sum(p.numel() for p in model.parameters())
    (ROOT / "diagnostics.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


def make_figures(histories):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for variant in VARIANTS:
        histories_arr = [histories[f"normal_{variant}_{s}"] for s in SEEDS]
        for ax, key in zip(axes, ["loss", "mse", "kl"]):
            values = np.array([[r[key] for r in h] for h in histories_arr])
            ax.plot(np.arange(1, 2001), np.median(values, axis=0), label=LABELS[variant], lw=1.1)
    for ax, title in zip(axes, ["Целевая функция", "Реконструкция MSE", "KL дивергенция"]):
        ax.set(title=title, xlabel="Эпоха", ylabel="На один объект")
        ax.set_xscale("log")
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / ".report" / "training.png", dpi=200)
    plt.close(fig)
    baseline = np.load(ROOT / ".report" / "baseline_outputs.npz")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].scatter(data_raw, baseline["reconstructed"] * np.ptp(data_raw) + data_raw.min(), s=18)
    axes[0].plot([170, 193], [170, 193], "--", color="gray")
    axes[0].set(xlabel="Исходный рост, см", ylabel="Реконструкция, см", title="Декодирование среднего z")
    axes[1].hist(data_raw, bins=np.arange(169.5, 194.5, 1), density=True, alpha=0.6, label="Исходные 50")
    axes[1].hist(baseline["generated"] * np.ptp(data_raw) + data_raw.min(), bins=20, density=True, alpha=0.7, label="Средние декодера 2000")
    axes[1].set(xlabel="Рост, см", ylabel="Плотность", title="Разброс выходов декодера")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / ".report" / "reconstruction.png", dpi=200)
    plt.close(fig)


def main():
    # Tiny matrices are run on CPU: MPS dispatch overhead dominates this model.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    (ROOT / ".report").mkdir(exist_ok=True)
    self_check()
    diagnostics()
    rows = []
    histories = {}
    for variant in VARIANTS:
        for seed in SEEDS:
            result, history = train(variant, seed, 2000, 1e-3)
            result["scenario"] = "normal"
            rows.append(result)
            histories[f"normal_{variant}_{seed}"] = history
        print(variant, "normal complete", flush=True)
    for scenario, bias, lr, epochs in [("high_lr", None, 0.5, 200), ("overflow", 100.0, 1e-3, 100)]:
        for variant in VARIANTS:
            for seed in SEEDS:
                result, history = train(variant, seed, epochs, lr, bias)
                result["scenario"] = scenario
                rows.append(result)
                histories[f"{scenario}_{variant}_{seed}"] = history
        print(scenario, "complete", flush=True)
    # Контроль learning rate при одинаковой длительности 200 эпох.
    for seed in SEEDS:
        result, history = train("baseline", seed, 200, 1e-3)
        result["scenario"] = "control_lr"
        rows.append(result)
        histories[f"control_lr_baseline_{seed}"] = history
    output = {"environment": {"python": platform.python_version(), "torch": torch.__version__,
               "numpy": np.__version__, "device": "cpu", "platform": platform.platform()},
              "seeds": SEEDS, "source_sha256": hashlib.sha256((ROOT / "vae_source.py").read_bytes()).hexdigest(),
              "data": {"n": len(data_raw), "min": float(data_raw.min()), "max": float(data_raw.max()),
                       "mean": float(data_raw.mean()), "std": float(data_raw.std(ddof=1))},
              "results": rows}
    (ROOT / "results.json").write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (ROOT / "histories.json").write_text(json.dumps(histories, ensure_ascii=False, allow_nan=False) + "\n")
    keys = sorted({k for row in rows for k in row})
    with (ROOT / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    make_figures(histories)
    print(json.dumps(output["environment"], ensure_ascii=False), flush=True)
    print("Self-check passed; results saved.", flush=True)


if __name__ == "__main__":
    main()
