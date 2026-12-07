"""
Esqueleto de simulação — Controle Não Linear aplicado à competição de línguas
(modelo de Abrams–Strogatz, 2003) e à sua versão espacial (reação–difusão em rede).

Só depende de numpy e matplotlib (integrador RK4 próprio, sem scipy).
Rode:  python ae_controle.py      -> gera as figuras fig*.png na mesma pasta

Modelo (escalar):
    dx/dt = c [ (1-x) x^a s  -  x (1-x)^a (1-s) ]
    x  = fração de falantes da língua X (ex.: indo-europeu), y = 1 - x
    s  = status/prestígio de X, em [0, 1]   <- ENTRADA DE CONTROLE u(t)
    a  = expoente de "atração" (Abrams–Strogatz estimaram a ~ 1.31)
    c  = escala de tempo

Forma afim no controle:  dx/dt = f(x) + g(x) s
    f(x) = -c x (1-x)^a
    g(x) =  c [ (1-x) x^a + x (1-x)^a ]   (> 0 em 0 < x < 1)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
EPS = 1e-9


# ---------------------------------------------------------------- modelo
def f_drift(x, a, c=1.0):
    x = np.clip(x, EPS, 1 - EPS)
    return -c * x * (1 - x) ** a


def g_input(x, a, c=1.0):
    x = np.clip(x, EPS, 1 - EPS)
    return c * ((1 - x) * x ** a + x * (1 - x) ** a)


def xdot(x, s, a, c=1.0):
    return f_drift(x, a, c) + g_input(x, a, c) * s


def x_star(s, a):
    """Equilíbrio interior (coexistência). Existe para a != 1 e 0<s<1."""
    r = ((1 - s) / s) ** (1.0 / (a - 1.0))
    return r / (1 + r)


def rk4(fun, x0, t):
    x = np.zeros((len(t),) + np.shape(x0))
    x[0] = x0
    for k in range(len(t) - 1):
        h = t[k + 1] - t[k]
        k1 = fun(t[k], x[k])
        k2 = fun(t[k] + h / 2, x[k] + h / 2 * k1)
        k3 = fun(t[k] + h / 2, x[k] + h / 2 * k2)
        k4 = fun(t[k] + h, x[k] + h * k3)
        x[k + 1] = np.clip(x[k] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0, 1.0)
    return x


# ------------------------------------------- Parte A: análise em malha aberta
def parte_a():
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    # A1 — retrato de fase 1D (dx/dt vs x) para a<1 e a>1
    xs = np.linspace(0, 1, 400)
    for a, cor in [(0.8, "tab:green"), (1.0, "tab:gray"), (1.31, "tab:red")]:
        ax[0].plot(xs, xdot(xs, 0.5, a), color=cor, label=f"a = {a}")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set(title="A1. Retrato de fase (s = 0.5)", xlabel="x", ylabel="dx/dt")
    ax[0].legend()

    # A2 — diagrama de bifurcação em s (equilíbrio interior)
    ss = np.linspace(0.02, 0.98, 300)
    for a, cor in [(0.8, "tab:green"), (1.31, "tab:red")]:
        estavel = a < 1  # derivada de f+gs em x* < 0 sse a < 1
        ax[1].plot(ss, x_star(ss, a), color=cor, ls="-" if estavel else "--",
                   label=f"x*, a={a} ({'estável' if estavel else 'instável'})")
    ax[1].axhline(0, color="k", lw=2)
    ax[1].axhline(1, color="k", lw=2)
    ax[1].set(title="A2. Bifurcação: x*(s)", xlabel="status s", ylabel="x*")
    ax[1].legend(fontsize=8)

    # A3 — trajetórias em malha aberta (a = 1.31): biestabilidade
    t = np.linspace(0, 40, 2001)
    for x0 in np.linspace(0.1, 0.9, 9):
        xt = rk4(lambda _t, x: xdot(x, 0.5, 1.31), x0, t)
        ax[2].plot(t, xt, color="tab:red", alpha=0.7)
    ax[2].axhline(0.5, color="k", ls="--", lw=0.8)
    ax[2].set(title="A3. Malha aberta, a=1.31, s=0.5\n(x*=0.5 é instável → uma língua morre)",
              xlabel="t", ylabel="x(t)")
    fig.tight_layout()
    fig.savefig(OUT / "figA_malha_aberta.png", dpi=130)


# --------------------------------- Parte B: estabilizar a coexistência (x_ref)
def sat(u):
    return np.clip(u, 0.0, 1.0)  # status físico só existe em [0, 1]


def ctrl_linearizacao(x, x_ref, a_hat, k=1.0):
    """Linearização por realimentação: impõe  e' = -k e."""
    v = -k * (x - x_ref)
    return sat((v - f_drift(x, a_hat)) / g_input(x, a_hat))


def ctrl_sliding(x, x_ref, a_hat, k=1.0, eta=0.3, phi=0.02):
    """Modo deslizante (camada-limite phi para evitar chattering)."""
    e = x - x_ref
    v = -k * e - eta * np.clip(e / phi, -1, 1)
    return sat((v - f_drift(x, a_hat)) / g_input(x, a_hat))


def parte_b():
    a_real, a_hat = 1.31, 1.15  # incerteza paramétrica: o controlador usa a errado
    x_ref, x0 = 0.35, 0.20
    t = np.linspace(0, 30, 3001)
    casos = {
        "malha aberta (s = 0.5)": lambda x: 0.5,
        "linearização (a_hat errado)": lambda x: ctrl_linearizacao(x, x_ref, a_hat),
        "sliding mode (a_hat errado)": lambda x: ctrl_sliding(x, x_ref, a_hat),
    }
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for nome, lei in casos.items():
        xt = rk4(lambda _t, x: xdot(x, lei(x), a_real), x0, t)
        st = np.array([lei(xi) for xi in xt])
        ax[0].plot(t, xt, label=nome)
        ax[1].plot(t, st, label=nome)
    ax[0].axhline(x_ref, color="k", ls="--", lw=0.8)
    ax[0].set(title=f"B. Estabilizando a coexistência x_ref={x_ref} (a real={a_real})",
              xlabel="t", ylabel="x(t)")
    ax[1].set(title="Esforço de controle s(t) (saturado em [0,1])", xlabel="t", ylabel="s(t)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "figB_malha_fechada.png", dpi=130)

    # imprime erro final, útil para a tabela do relatório
    for nome, lei in list(casos.items())[1:]:
        xt = rk4(lambda _t, x: xdot(x, lei(x), a_real), x0, t)
        print(f"[B] {nome:32s} erro final = {xt[-1] - x_ref:+.4f}")


# --------------- Parte C: rede espacial (Abrams–Strogatz + difusão discreta)
def laplaciano_1d(n):
    L = -2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    L[0, 0] = L[-1, -1] = -1  # fronteira de Neumann (sem fluxo)
    return L


def parte_c():
    n, D, a, s_ie = 80, 0.4, 1.31, 0.62  # IE com status levemente maior
    L = laplaciano_1d(n)
    reg = np.arange(50, 62)               # "região protegida" (só aqui há atuação)
    x_ref = 0.30
    t = np.linspace(0, 260, 13001)
    x0 = np.where(np.arange(n) < 8, 0.95, 0.02)  # foco inicial à esquerda (estepe)

    def rede(controlado):
        def fun(_t, x):
            s = np.full(n, s_ie)
            if controlado:
                difusao = D * (L @ x)
                e = x[reg] - x_ref
                v = -1.5 * e
                # linearização incluindo o acoplamento difusivo dos vizinhos
                s[reg] = sat((v - difusao[reg] - f_drift(x[reg], a)) / g_input(x[reg], a))
            return xdot(x, s, a) + D * (L @ x)
        return rk4(fun, x0, t)

    X_ab, X_mf = rede(False), rede(True)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for axi, X, tit in [(ax[0], X_ab, "C1. Malha aberta: frente de onda"),
                        (ax[1], X_mf, "C2. Controle só na região protegida")]:
        im = axi.imshow(X.T, aspect="auto", origin="lower", cmap="viridis",
                        extent=[t[0], t[-1], 0, n], vmin=0, vmax=1)
        axi.axhspan(reg[0], reg[-1] + 1, color="w", alpha=0.15)
        axi.set(title=tit, xlabel="t", ylabel="célula (espaço)")
    fig.colorbar(im, ax=ax[1], label="x (fração IE)")

    # velocidade da frente (posição onde x cruza 0.5)
    pos = np.array([np.argmax(row < 0.5) for row in X_ab])
    ok = (pos > 15) & (pos < 45)
    c_est = np.polyfit(t[ok], pos[ok], 1)[0] if ok.sum() > 10 else np.nan
    ax[2].plot(t, pos)
    ax[2].set(title=f"C3. Posição da frente (malha aberta)\nvelocidade ≈ {c_est:.3f} células/t",
              xlabel="t", ylabel="célula onde x = 0.5")
    fig.tight_layout()
    fig.savefig(OUT / "figC_rede_espacial.png", dpi=130)
    print(f"[C] velocidade estimada da frente = {c_est:.3f} células por unidade de tempo")
    print(f"[C] x médio na região protegida (final): aberta={X_ab[-1, reg].mean():.3f}"
          f"  controlada={X_mf[-1, reg].mean():.3f}  (ref {x_ref})")


if __name__ == "__main__":
    parte_a()
    parte_b()
    parte_c()
    print("Figuras salvas em", OUT)

