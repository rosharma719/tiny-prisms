"""Supply-demand geometry, based on Sun et al. arXiv:2611.21596v1, eqs 2–10.
Use aligned 2-D H/Z, e.g. one slot across independent episodes. FP32 statistics.
The caller supplies its existing nonnegative demand regularizer D.
"""
import math
import torch


def covariance(u, eps=1e-6):
    u = u.float()
    n, d = u.shape
    if n < 2 or d < 1:
        raise ValueError('need >=2 samples and >=1 feature')
    c = u - u.mean(0)
    return c, c.T @ c / n, u.square().mean().clamp_min(eps)


def excitation(u, gamma=9., eps=1e-6):
    c, s, e = covariance(u, eps)
    n, d = c.shape
    m = min(d, n-1)
    return torch.linalg.slogdet(torch.eye(d, device=u.device) + gamma*s/e)[1] / (m*math.log1p(gamma*d/m))


def transmission(h, z, gamma=9., rho=1e-3, eps=1e-6):
    a, s, _ = covariance(h, eps)
    b, t, _ = covariance(z, eps)
    n, d = a.shape
    p = b.shape[1]
    eye_h = torch.eye(d, device=h.device)
    eye_z = torch.eye(p, device=z.device)
    lh = torch.linalg.cholesky(s + rho*s.diag().mean().clamp_min(eps)*eye_h)
    lz = torch.linalg.cholesky(t + rho*t.diag().mean().clamp_min(eps)*eye_z)
    k = torch.linalg.solve_triangular(lh, a.T@b/n, upper=False)
    k = torch.linalg.solve_triangular(lz, k.T, upper=False).T
    return torch.linalg.slogdet(eye_z+gamma*k.T@k)[1]/(min(n-1,d,p)*math.log1p(gamma))


def supply_loss(h, z, demand, gamma=9., rho=1e-3, eps=1e-6, alpha=.5):
    if h.ndim != 2 or z.ndim != 2 or h.shape[0] != z.shape[0]:
        raise ValueError('H and Z must be aligned 2-D sample matrices')
    with torch.autocast(device_type=h.device.type, enabled=False):
        h, z = h.float(), z.detach().float()
        with torch.no_grad():
            d0 = demand(torch.zeros_like(z)).clamp_min(eps)
            qr = (1-demand(z)/d0).clamp(0,1)
            qe = excitation(z,gamma,eps).clamp(0,1)
            q = ((1-alpha)*(qr+eps).log()+alpha*(qe+eps).log()).exp()
        ke = excitation(h,gamma,eps)
        kt = transmission(h,z,gamma,rho,eps)
        k = torch.minimum(ke,kt)
        loss = ((q+eps).log()-(k+eps).log()).relu().square()
        return loss, dict(q=q.detach(), k_exc=ke.detach(), k_tr=kt.detach(), active=(k<q).detach())


def diagnostics(u, eps=1e-12):
    with torch.no_grad():
        _, s, e = covariance(u, eps)
        eig = torch.linalg.eigvalsh(s).clamp_min(0)
        p = eig/eig.sum().clamp_min(eps)
        return dict(variation_fraction=float(s.diag().mean()/e), effective_rank=float(torch.exp(-(p*(p+eps).log()).sum())) if eig.sum()>eps else 0., excitation=float(excitation(u)))
