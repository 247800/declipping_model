import torch
from unet import center_crop_1d

default_resolutions = (512, 1024, 2048)  # n_fft, hop = n_fft // 4
eps = 1e-10


def _flatten(x):
    """Accept [T], [B, T] or [B, 1, T]; return [B, T]."""
    if x.ndim == 1:
        return x.unsqueeze(0)
    if x.ndim == 3:
        return x.reshape(-1, x.size(-1))
    if x.ndim == 2:
        return x
    raise ValueError(f"Unsupported tensor shape: {tuple(x.shape)}")


def _power_spec(x, n_fft, hop):
    window = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    spec = torch.stft(
        x, n_fft=n_fft, hop_length=hop, win_length=n_fft,
        window=window, center=True, return_complex=True,
    )
    return spec.real ** 2 + spec.imag ** 2  # |X|^2, shape [B, K, T]


def log_spectral_distance(estimate, reference, n_fft = 2048, hop_length = None, eps = eps, reduction = "mean"):
    """LSD for one STFT resolution, computed per (reference, estimate) pair.
    If the lengths differ, the longer signal is center-cropped to match the shorter one.
    """
    hop_length = hop_length or n_fft // 4
    ref = _flatten(reference).float()
    est = _flatten(estimate).float()
    if ref.shape[0] != est.shape[0]:
        raise ValueError(f"Batch size mismatch: {ref.shape[0]} vs {est.shape[0]}")
    common = min(ref.size(-1), est.size(-1))
    ref = center_crop_1d(ref, common)
    est = center_crop_1d(est, common)

    p_ref = _power_spec(ref, n_fft, hop_length)
    p_est = _power_spec(est, n_fft, hop_length)

    diff = torch.log10(p_ref + eps) - torch.log10(p_est + eps)  # [B, K, T]
    lsd_frames = torch.sqrt(torch.mean(diff ** 2, dim=1))       # RMS over bins -> [B, T]
    lsd_pair = lsd_frames.mean(dim=-1)                          # mean over frames -> [B]

    if reduction == "none":
        return lsd_pair
    if reduction == "mean":
        return lsd_pair.mean()
    raise ValueError("reduction must be 'mean' or 'none'")


def multi_resolution_lsd(estimate, reference, n_ffts = default_resolutions, eps = eps, reduction = "mean"):
    """MR-LSD: arithmetic mean of LSD over several STFT resolutions."""
    values = [
        log_spectral_distance(estimate=estimate, reference=reference, n_fft=n, eps=eps, reduction="none")
        for n in n_ffts
    ]
    mr = torch.stack(values, dim=0).mean(dim=0)  # [B]
    if reduction == "none":
        return mr
    if reduction == "mean":
        return mr.mean()
    raise ValueError("reduction must be 'mean' or 'none'")


def lsd_and_mrlsd(estimate, reference, n_ffts = default_resolutions, lsd_n_fft = 2048, eps = eps, reduction = "mean"):
    """
    Return (LSD at `lsd_n_fft`, MR-LSD over `n_ffts`); each resolution is computed once.
    `lsd_n_fft` must be one of `n_ffts`.
    """
    if lsd_n_fft not in n_ffts:
        raise ValueError(f"lsd_n_fft={lsd_n_fft} must be in n_ffts={tuple(n_ffts)}")

    per_resolution = {
        n: log_spectral_distance(estimate=estimate, reference=reference, n_fft=n, eps=eps, reduction="none")
        for n in n_ffts
    }  # {n_fft: [B]}

    lsd_pair = per_resolution[lsd_n_fft]
    mr_lsd = torch.stack(list(per_resolution.values()), dim=0).mean(dim=0)

    if reduction == "none":
        return lsd_pair, mr_lsd
    if reduction == "mean":
        return lsd_pair.mean(), mr_lsd.mean()
    raise ValueError("reduction must be 'mean' or 'none'")


if __name__ == "__main__":
    import math

    torch.manual_seed(0)
    a = torch.randn(4, 1, 22050)

    # identical signals -> 0
    assert multi_resolution_lsd(a, a).item() < 1e-6

    # gain of 2 -> power ratio 4 in every bin -> LSD = log10(4) (eps is negligible)
    expected = math.log10(4.0)
    got = log_spectral_distance(2.0 * a, a, n_fft=1024).item()
    print(f"gain x2: {got:.5f} (expected {expected:.5f})")
    assert abs(got - expected) < 1e-3

    # symmetry and length handling in both directions (estimate shorter / longer than reference)
    noisy = a + 0.1 * torch.randn_like(a)
    noisy_short = noisy[..., 191:-191]
    d1 = multi_resolution_lsd(noisy_short, a).item()   # estimate shorter than reference
    d2 = multi_resolution_lsd(noisy, a[..., 191:-191]).item()  # estimate longer than reference
    print(f"estimate shorter: {d1:.5f}, estimate longer: {d2:.5f}")
    assert d1 > 0 and d2 > 0

    # noisy copy is worse than identical
    print("noisy:", multi_resolution_lsd(a + 0.1 * torch.randn_like(a), a).item())
