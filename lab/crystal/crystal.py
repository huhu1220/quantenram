"""A simulated holographic crystal that stores numbers as light gratings.

Every parameter becomes its own grating (its own spatial frequency) in a cube of n x n x n
points. All gratings lie on top of each other. Then the material goes wrong in several ways,
and every parameter is read back with "its" beam (first Born approximation, which is a Fourier
transform of the crystal). The strength of the defects is assumed, not measured on real material.
"""
import math

import torch


class Material:
    """All defects. 0 or None means perfect."""

    def __init__(s, sat=None, grain=0.0, warp=0.0, bubbles=0.0, absorption=0.0, page=0.0, cut=0.0, detector=0.0, bits=None):
        s.sat = sat                # largest possible index change / rms of the pattern
        s.grain = grain            # random grain per point / rms of the pattern
        s.warp = warp              # distortion of the material as a phase error (rad, rms)
        s.bubbles = bubbles        # share of the volume lost to small bubbles
        s.absorption = absorption  # loss of amplitude (alpha * L) through the cube
        s.page = page              # brightness error per page (relative)
        s.cut = cut                # share of the cube that is cut off in ONE piece
        s.detector = detector      # noise when reading, relative to |x|, new every time
        s.bits = bits              # resolution of the incoming light

    @classmethod
    def level(cls, q):
        """1 = good, 2 = medium, 3 = bad material (all defects doubled, tripled)."""
        return cls(sat=4 / q, grain=0.2 * q, warp=0.15 * q, bubbles=0.01 * q, absorption=0.1 * q, page=0.02 * q,
                   detector=0.02 * q, bits=8)


class Crystal:
    def __init__(s, n=256, spacing=2, seed=0):
        s.n, s.d, s.m = n, spacing, n // spacing  # m x m parameters per page, m pages
        s.g = torch.Generator().manual_seed(seed)

    def _smooth_field(s, waves=3.0, c=24):
        """Smooth random field with rms 1: made coarse, then interpolated."""
        z = torch.randn(1, 1, c, c, c, generator=s.g)
        f = torch.fft.fftfreq(c) * c
        keep = torch.exp(-(f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None, :] ** 2) / (2 * waves**2))
        z = torch.fft.ifftn(torch.fft.fftn(z[0, 0]) * keep).real[None, None]
        z = torch.nn.functional.interpolate(z, size=(s.n,) * 3, mode="trilinear", align_corners=True)[0, 0]
        return (z - z.mean()) / z.std()

    def _bubbles(s, share):
        mask = torch.ones((s.n,) * 3)
        gone = 0.0
        while gone < share * s.n**3:
            r = float(torch.rand(1, generator=s.g) * s.n / 24 + s.n / 64)
            c = (torch.rand(3, generator=s.g) * s.n).tolist()
            lo, hi = [max(0, int(x - r)) for x in c], [min(s.n, int(x + r) + 2) for x in c]
            a = [torch.arange(p, q) - x for p, q, x in zip(lo, hi, c)]
            ball = (a[0][:, None, None] ** 2 + a[1][None, :, None] ** 2 + a[2][None, None, :] ** 2) <= r * r
            part = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            gone += float(part[ball].sum())
            part[ball] = 0.0
        return mask

    def through(s, w, mat):
        """w: (pages, m, m) -> same shape, read back from the crystal."""
        n, d, m, pages = s.n, s.d, s.m, w.shape[0]
        phase = lambda k: torch.exp(1j * 2 * math.pi * torch.rand(k, generator=s.g))
        # slightly irregular beam angles, otherwise the pattern would just repeat d**3 times
        jitter = lambda k: d * torch.arange(k) + torch.randint(0, d, (k,), generator=s.g)
        ip, ir, ic = jitter(pages), jitter(m), jitter(m)
        at = (ip[:, None, None], ir[None, :, None], ic[None, None, :])
        ph = phase(pages)[:, None, None] * phase(m)[None, :, None] * phase(m)[None, None, :]
        waves = torch.zeros((n, n, n), dtype=torch.complex64)
        written = w * (1 + mat.page * torch.randn(pages, 1, 1, generator=s.g)) if mat.page else w
        waves[at] = (written * ph).to(torch.complex64)
        b = torch.fft.ifftn(waves, norm="ortho")
        rms = float((b.real.square().mean() + b.imag.square().mean()).sqrt())
        if mat.sat:  # at some point the material is "full"
            q = b.abs().div_(mat.sat * rms).clamp_(min=1e-6)
            b.mul_(torch.tanh(q).div_(q))
        if mat.warp:
            fi = s._smooth_field().mul_(mat.warp)
            b.mul_(torch.complex(torch.cos(fi), torch.sin(fi)))
        if mat.absorption:
            b.mul_(torch.exp(-mat.absorption * (torch.arange(n) / n))[:, None, None])
        if mat.bubbles:
            b.mul_(s._bubbles(mat.bubbles))
        if mat.grain:
            b.add_(torch.view_as_complex(torch.randn((n, n, n, 2), generator=s.g).mul_(mat.grain * rms / math.sqrt(2))))
        if mat.cut:
            b[:, :, : int(round(mat.cut * n))] = 0
        r = torch.fft.fftn(b, norm="ortho")[at] * ph.conj()
        gain = (r * w).sum() / (w * w).sum()  # one calibration number per cube, nothing else
        return (r / gain).real.to(torch.float32)


if __name__ == "__main__":  # each defect against theory, about ten seconds
    k = Crystal(256)
    w = torch.randn(k.m, k.m, k.m, generator=torch.Generator().manual_seed(1))
    error = lambda mat: float((k.through(w, mat) - w).square().mean().sqrt() / w.square().mean().sqrt())
    print(f"perfect crystal      {error(Material()):.1e}")
    for g in (0.2, 0.4, 0.8):
        print(f"grain {g:<4}  error {error(Material(grain=g)):.4f}   theory {g * (1 / 16) ** 0.5:.4f}")
    for f in (0.01, 0.05, 0.1):
        print(f"bubbles {f:<4}  error {error(Material(bubbles=f)):.4f}   theory {(f / (1 - f) / 16) ** 0.5:.4f}")
    for q in (1, 2, 3):
        print(f"material level {q}: error {error(Material.level(q)):.4f}")
