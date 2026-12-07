"""Figuras do guia da página abrams-strogatz-espacial.html.

Reimplementa em numpy exatamente o mesmo modelo da página (grade 128 x 128,
Euler explícito, dt = 0,1, bordas sem fluxo, 5 palavras do leque, controle da
linha de Benrath) e gera as figuras usadas no guia.

Uso: python figuras.py   (≈ 1 min)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).parent / "fig"
OUT.mkdir(exist_ok=True)

# ---------- parâmetros da página ----------
N = 128
A_EXP, C, D = 1.31, 1.0, 1.0
DT = min(0.2 / D, 0.1 / C)
BETA = 0.012
WORDS = [("ich / ik", 26), ("machen / maken", 40), ("Dorf / dorp", 54),
         ("das / dat", 68), ("Apfel / appel", 84)]
J_EAST = 50
CW, P_HAT0, K_LIN, U_MAX = 1, 4.0, 0.05, 0.15

AZUL, LARANJA, CINZA = "#257de0", "#f47230", "#666666"
CMAP = LinearSegmentedColormap.from_list(
    "div", ["#a12a2b", "#ee8a8a", "#efefef", "#84b9f3", "#1757ac"])
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def f(x, s, a=A_EXP, c=C):
    x = np.clip(x, 0, 1)
    return c * ((1 - x) * x**a * s - x * (1 - x)**a * (1 - s))


def jstar(jW):
    i = np.arange(N)
    i0, i1 = 0.12 * N, 0.68 * N
    u = np.clip((i - i0) / (i1 - i0), 0, 1)
    g = 1 - u * u * (3 - 2 * u)
    return J_EAST + (jW - J_EAST) * g


def campo_s(js, beta=BETA):
    j = np.arange(N)[:, None]
    return np.clip(0.5 + beta * (j - js[None, :]), 0.02, 0.98)


def passo(X, S, du=0.0):
    P = np.pad(X, 1, mode="reflect")
    lap = P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:] - 4 * X
    s = S if du == 0 else np.clip(S + du, 0.01, 0.99)
    v = X + DT * (D * lap + f(X, s))
    v[v < 1e-9] = 0
    v[v > 1 - 1e-9] = 1
    return v


def contorno(X):
    """Primeira travessia de x = 0,5 vindo do norte, por coluna (NaN se não há)."""
    p, q = X[:-1], X[1:]
    hit = (p < 0.5) & (q >= 0.5)
    tem = hit.any(axis=0)
    j = hit.argmax(axis=0)
    cols = np.arange(N)
    pj, qj = X[j, cols], X[j + 1, cols]
    y = j + (0.5 - pj) / np.where(qj != pj, qj - pj, 1)
    return np.where(tem, y, np.nan)


class Leque:
    def __init__(self, beta=BETA):
        self.js = [jstar(jw) for _, jw in WORDS]
        self.S = [campo_s(js, beta) for js in self.js]
        self.X = []
        for _ in WORDS:
            X = np.zeros((N, N)); X[N - 10:] = 1
            self.X.append(X)
        self.t, self.u = 0.0, 0.0

    def p(self):
        c = contorno(self.X[CW]); ok = ~np.isnan(c)
        return np.mean(self.js[CW][ok] - c[ok]) if ok.sum() > N / 2 else np.nan

    def controle(self, lei, pref, K=0.12, phi=10**-0.5):
        p = self.p()
        if lei == "off" or np.isnan(p):
            self.u = 0.0; return p
        e, ueq = p - pref, BETA * (p - P_HAT0)
        v = ueq - K * np.clip(e / phi, -1, 1) if lei == "smc" else ueq - K_LIN * e
        self.u = float(np.clip(v, -U_MAX, U_MAX))
        return p

    def rodar(self, T, lei="off", pref=0.0, registro=None, so_controlada=False, **kw):
        n = int(round(T / DT))
        for k in range(n):
            p = self.controle(lei, pref, **kw)
            for w in range(len(WORDS)):
                if so_controlada and w != CW:
                    continue
                self.X[w] = passo(self.X[w], self.S[w], self.u if w == CW else 0.0)
            self.t += DT
            if registro is not None and k % 5 == 0:
                registro(self, p)


# ---------- figura 1: reação e ∫f ----------
def fig_reacao():
    x = np.linspace(0, 1, 400)
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for s, cor, ls in [(0.6, AZUL, "-"), (0.5, "k", "--"), (0.4, LARANJA, "-")]:
        ax.plot(x, f(x, s), color=cor, ls=ls, lw=2, label=f"s = {s:.1f}".replace(".", ","))
    ax.axhline(0, color=CINZA, lw=0.8)
    ax.set_xlabel("x (fração local que usa a forma deslocada)")
    ax.set_ylabel("f(x)")
    ax.legend(frameon=False)
    ax.set_title("Reação de Abrams–Strogatz (a = 1,31): biestável, com x = 0 e x = 1 estáveis", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "fig1_reacao.png", dpi=200); plt.close(fig)


# ---------- figuras 2 a 4: o leque ----------
def fig_leque():
    L = Leque()
    hist = {k: [] for k in range(len(WORDS))}
    tempos = []
    snaps = {}

    def reg(obj, _p):
        tempos.append(obj.t)
        for k in range(len(WORDS)):
            hist[k].append(contorno(obj.X[k])[2])

    for alvo in (40, 120, 400):
        L.rodar(alvo - L.t, registro=reg)
        snaps[alvo] = [X.copy() for X in L.X]

    # fig 2: mapas em três instantes
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.7))
    for ax, (tt, Xs) in zip(axs, snaps.items()):
        ax.imshow(Xs[CW], cmap=CMAP, vmin=0, vmax=1, origin="upper", extent=(0, N, N, 0))
        for k, (nome, _) in enumerate(WORDS):
            ax.plot(np.arange(N) + 0.5, L.js[k] + 0.5, "k--", lw=0.8, alpha=0.7)
            ax.plot(np.arange(N) + 0.5, contorno(Xs[k]) + 0.5, "k-", lw=2.0 if k == CW else 1.1)
        ax.set_title(f"t = {tt}")
        ax.set_xticks([]); ax.set_yticks([])
    for k, (nome, _) in enumerate(WORDS):
        axs[2].text(2, L.js[k][2] - 1.5, nome, fontsize=7.5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    axs[0].text(N - 2, 4, "N · baixo alemão", ha="right", va="top", fontsize=8, color="white")
    axs[0].text(N - 2, N - 3, "S · alto alemão", ha="right", va="bottom", fontsize=8, color="white")
    fig.suptitle("A forma deslocada (azul) sobe do sul e trava; tracejado = previsão s = ½, contínuo = simulação "
                 "(cor: machen/maken)", fontsize=9.5)
    fig.tight_layout(); fig.savefig(OUT / "fig2_leque_tempo.png", dpi=200); plt.close(fig)

    # fig 3: posição da isoglossa no oeste ao longo do tempo
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    cores = plt.cm.viridis(np.linspace(0, 0.9, len(WORDS)))
    for k, (nome, jw) in enumerate(WORDS):
        ax.plot(tempos, hist[k], color=cores[k], lw=2, label=nome)
        ax.axhline(jw, color=cores[k], ls="--", lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("tempo t"); ax.set_ylabel("linha da isoglossa no oeste\n(0 = norte)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("Cada palavra trava na sua linha prevista (tracejado)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "fig3_travamento.png", dpi=200); plt.close(fig)

    # fig 4: corte vertical na coluna 20
    col = 20
    j = np.arange(N)
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.plot(j, L.X[CW][:, col], color=AZUL, lw=2, label="x no corte")
    ax.plot(j, L.S[CW][:, col], color=LARANJA, lw=2, label="status s(y)")
    ax.axhline(0.5, color=CINZA, ls="--", lw=0.8)
    ax.axvline(L.js[CW][col], color=CINZA, ls="--", lw=0.8)
    ax.text(L.js[CW][col] + 2, 0.92, f"y* = {L.js[CW][col]:.1f} (s = ½)".replace(".", ","), fontsize=8.5)
    ax.set_xlabel("posição de norte (0) a sul (127), em células"); ax.set_ylabel("x  ·  s")
    ax.legend(frameon=False, loc="center right")
    ax.set_title("Corte vertical (coluna 20): a frente para exatamente onde s cruza ½", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "fig4_corte.png", dpi=200); plt.close(fig)

    erros = [np.nanmean(np.abs(contorno(L.X[k]) - L.js[k])) for k in range(len(WORDS))]
    return L, erros


# ---------- figuras 5 e 6: controle ----------
def base_travada(L0):
    L = Leque()
    L.X = [X.copy() for X in L0.X]
    L.t = 0.0
    return L


def ensaio(L0, lei, plano, **kw):
    """plano = [(duração, p_ref), ...]; só a palavra controlada é integrada (as outras não afetam)."""
    L = base_travada(L0)
    reg = {"t": [], "p": [], "u": [], "r": []}
    for T, pref in plano:
        def r(obj, p, pref=pref):
            reg["t"].append(obj.t); reg["p"].append(p); reg["u"].append(obj.u); reg["r"].append(pref)
        L.rodar(T, lei=lei, pref=pref, registro=r, so_controlada=True, **kw)
    return {k: np.array(v) for k, v in reg.items()}, L


def fig_controle(L0):
    plano = [(150, 8.0), (150, -6.0)]
    smc, Ls = ensaio(L0, "smc", plano)
    lin, Ll = ensaio(L0, "lin", plano)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 4.8), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    a1.plot(smc["t"], smc["r"], color=CINZA, ls="--", lw=1.2, label="p_ref")
    a1.plot(smc["t"], smc["p"], color=AZUL, lw=2, label="sliding mode")
    a1.plot(lin["t"], lin["p"], color="#7b4fc9", lw=2, label="linearização")
    a1.set_ylabel("p (células, + = norte)")
    a1.legend(frameon=False, fontsize=8, ncol=3, loc="lower left")
    a1.set_title("Mesmo modelo errado (p̂₀ = 4): erro de regime 0,13 (SMC) × 0,96 (linearização)", fontsize=9.5)
    a2.plot(smc["t"], smc["u"], color=LARANJA, lw=2, label="u (SMC)")
    a2.plot(lin["t"], lin["u"], color="#c9a04f", lw=1.5, label="u (linearização)")
    for v in (-U_MAX, U_MAX):
        a2.axhline(v, color=CINZA, ls="--", lw=0.8)
    a2.set_ylabel("u"); a2.set_xlabel("tempo t (desde que o controle foi ligado)")
    a2.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "fig5_controle.png", dpi=200); plt.close(fig)

    def regime(reg, t0, t1):
        m = (reg["t"] > t0) & (reg["t"] < t1)
        return reg["p"][m].mean() - reg["r"][m].mean(), reg["u"][m].mean()

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    resultados = {"smc": regime(smc, 120, 150), "lin": regime(lin, 120, 150)}
    for K, cor in [(0.12, AZUL), (0.06, "#3aa17e"), (0.03, LARANJA)]:
        reg, _ = ensaio(L0, "smc", [(700, 8.0)], K=K)
        ax.plot(reg["t"], reg["p"], color=cor, lw=2, label=f"K = {K:.2f}".replace(".", ","))
        resultados[f"K{K}"] = regime(reg, 650, 700)
    ax.axhline(8, color=CINZA, ls="--", lw=1)
    ax.axhline(-U_MAX / BETA, color=CINZA, ls=":", lw=1)
    ax.text(5, -U_MAX / BETA + 0.4, "u satura: p = −0,15/β = −12,5", fontsize=8, color=CINZA)
    ax.text(5, 8.4, "p_ref = 8", fontsize=8, color=CINZA)
    ax.set_xlabel("tempo t"); ax.set_ylabel("p (células)")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    ax.set_title("Condição K > Δ = 0,048: com K = 0,03 a linha escapa até o atuador saturar", fontsize=9.5)
    fig.tight_layout(); fig.savefig(OUT / "fig6_ganho_K.png", dpi=200); plt.close(fig)
    return resultados


if __name__ == "__main__":
    fig_reacao()
    L, erros = fig_leque()
    print("erro médio das isoglossas (células):", [round(e, 2) for e in erros])
    res = fig_controle(L)
    for k, (e, u) in res.items():
        print(f"{k}: erro de regime {e:+.3f}, u {u:+.4f}")
