"""Compare uncapped diagonal and exact row-local MP weight eligibility at a checkpoint."""
import argparse
import contextlib
from copy import deepcopy
import json
import sys

import torch

import _bootstrap
import mpn
import tasks


@torch.no_grad()
def compare(net, inputs, chunk_size=1):
    """Pool squared errors over held-out trials and time. Only one chunk needs full P."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    trials, steps, _ = inputs.shape
    totals = inputs.new_zeros(len(net.mp_layers), 3, dtype=torch.float64)
    sums = [totals.new_zeros(steps, layer.n_output) for layer in net.mp_layers]
    sums_sq = [torch.zeros_like(s) for s in sums]
    diagonal = [deepcopy(layer) for layer in net.mp_layers]
    eta_lam = [layer._eta_lam_full() for layer in net.mp_layers]
    for layer in diagonal:
        layer.assert_local_config()
        layer.rflo_trace_rho = None
    for chunk in inputs.split(chunk_size):
        net.reset_state(B=len(chunk))
        for exact, diag in zip(net.mp_layers, diagonal):
            exact.reset_local_learning_state(B=len(chunk))
            diag.reset_state(B=len(chunk))
            diag.reset_diag_rflo_state(B=len(chunk))
        for t, u in enumerate(net._standardize_input(chunk).unbind(1)):
            _, h, _, phi, _, blocks, contexts = net._forward_local_stack(
                u, return_blocks=True, return_norm=True)
            for n, (exact, diag) in enumerate(zip(net.mp_layers, diagonal)):
                x = contexts[n][0]
                e, bias = exact.compute_exact_rowlocal_eligibility(x, phi[n])
                a, bias_diag = diag.compute_diag_rflo_eligibility(x, phi[n])
                totals[n, 0] += (a.double() - e.double()).square().sum()
                totals[n, 1] += e.double().square().sum()
                totals[n, 2] += mpn.group_coactivation(x, exact.input_groups)[0] * len(chunk)
                post = h[n + 1].double()
                sums[n][t] += post.sum(0)
                sums_sq[n][t] += post.square().sum(0)
                exact.update_exact_rowlocal_traces(x, e, bias, eta_lam=eta_lam[n])
                diag.update_diag_rflo_traces(x, a, bias_diag, eta_lam=eta_lam[n])
                for layer in (exact, diag):
                    layer.update_M_matrix_local_fast(x, blocks[n], *eta_lam[n])
    rows = []
    for n, (err_sq, ref_sq, coact) in enumerate(totals.tolist()):
        var = sums_sq[n] / trials - (sums[n] / trials).square()
        rows.append(dict(layer=n, relative_eligibility_error=(err_sq / ref_sq)**0.5 if ref_sq else None,
                         input_coactivation=coact / (trials * steps),
                         output_across_trial_rms_std=var.clamp_min(0).mean().sqrt().item()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.trials < 2 or args.chunk_size < 1:
        parser.error("specify at least two trials and a positive chunk size")
    checkpoint = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    params = checkpoint["net_params"]
    if params["net_type"] != "dmpn":
        parser.error("expected a deep MPN checkpoint")
    with contextlib.redirect_stdout(sys.stderr):
        model = mpn.DeepMultiPlasticNet(params, verbose=False).to(device=args.device, dtype=torch.float64)
    model.load_state_dict(checkpoint["state_dict"])
    task = tasks.make_task(checkpoint["ruleset"])
    train_params = dict(checkpoint["train_params"], valid_n_batch=args.trials)
    inputs, _, _ = task.valid_batch(checkpoint["task_params"], train_params,
                                    torch.device(args.device), model.W_output.dtype)
    print(json.dumps(dict(trials=len(inputs), layers=compare(model, inputs, args.chunk_size)),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
