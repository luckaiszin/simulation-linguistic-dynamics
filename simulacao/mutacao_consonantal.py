"""
Segunda mutação consonantal do alto-alemão como onda biestável que TRAVA.
(ik -> ich, maken -> machen, dat -> das, Appel -> Apfel)

A forma "mutada" nasce no sul (região alpina) e se espalha para o norte, mas cada
palavra para numa linha diferente (Speyer, Benrath, Uerdingen...): o leque renano.

Modelo (por palavra w, em cada célula i do eixo sul -> norte):
    dx/dt = R(x; s) + D * Laplaciano(x)
    R(x; s) = c [ (1-x) x^a s - x (1-x)^a (1-s) ]       (Abrams-Strogatz)
    x = fração que usa a forma mutada (ich), s = prestígio da forma mutada

Resultado-chave (dá para provar à mão): numa onda biestável o sinal da velocidade
da frente é o sinal de  integral_0^1 R(x) dx = c (2s - 1) / ((a+1)(a+2)).
    s > 1/2 -> a frente avança para o norte;  s < 1/2 -> recua;  s = 1/2 -> trava.
Se o prestígio cai para o norte, s(i) = 1/2 - beta (i - i*), a frente trava em i*.
Palavras diferentes têm i* diferentes -> várias isoglossas -> o "leque".

Rode:  python mutacao_consonantal.py   -> figuras fig1..fig4 na mesma pasta.
Só depende de numpy e matplotlib. Geografia ESTILIZADA (não é um mapa real).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
A, C, EPS = 1.31, 1.0, 1e-9

# linhas "naturais" de parada (em células, sul -> norte), ordem real sul -> norte
PALAVRAS = {
    "Apfel / Appel (linha de Speyer)": 30,
    "das / dat (linha de St. Goar)": 44,
    "machen / maken (linha de Benrath)": 58,
    "ich / ik (linha de Uerdingen)": 70,
}
BETA = 0.012  # queda do prestígio por célula rumo ao norte


# ------------------------------------------------------------------ modelo
def reacao(x, s, a=A):
    x = np.clip(x, EPS, 1 - EPS)
    return C * ((1 - x) * x ** a * s - x * (1 - x) ** a * (1 - s))


def lap1d(x):
    """Laplaciano discreto no último eixo, fronteira sem fluxo (Neumann)."""
    p = np.concatenate([x[..., :1], x, x[..., -1:]], axis=-1)
    return p[..., 2:] - 2 * x + p[..., :-2]


def lap2d(X):
    """Laplaciano 2D nos dois últimos eixos (i = sul->norte, j = oeste->leste)."""
    pad = [(0, 0)] * (X.ndim - 2) + [(1, 1), (1, 1)]
    P = np.pad(X, pad, mode="edge")
    return (P[..., 2:, 1:-1] + P[..., :-2, 1:-1] + P[..., 1:-1, 2:]
            + P[..., 1:-1, :-2] - 4 * X)


def rk4_passo(fun, x, h):
    k1 = fun(x)
    k2 = fun(x + h / 2 * k1)
    k3 = fun(x + h / 2 * k2)
    k4 = fun(x + h * k3)
    return np.clip(x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0, 1.0)


def frente(perfil):
    """Posição (contínua) onde x cruza 0.5 vindo do sul. É a isoglossa medida."""
    abaixo = np.nonzero(perfil < 0.5)[0]
    if len(abaixo) == 0:
        return float(len(perfil))
    k = abaixo[0]
    if k == 0:
        return 0.0
    return k - 1 + (perfil[k - 1] - 0.5) / (perfil[k - 1] - perfil[k])


# -------------------------------------- Parte 1: velocidade da frente vs s
def velocidade(s, D, n=260, h=0.1, t1=40.0, t2=120.0):
    x = np.where(np.arange(n) < n // 2, 1.0, 0.0)
    fun = lambda x: reacao(x, s) + D * lap1d(x)
    t, p1 = 0.0, None
    while t < t2 - 1e-9:
        x = rk4_passo(fun, x, h)
        t += h
        if p1 is None and t >= t1:
            p1 = frente(x)
    return (frente(x) - p1) / (t2 - t1)


def parte1():
    ss = np.linspace(0.30, 0.70, 33)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    kappa = {}
    for D, cor in [(1.0, "tab:blue"), (0.03, "tab:orange")]:
        v = np.array([velocidade(s, D) for s in ss])
        ax[0].plot(ss, v, "o-", ms=3, color=cor, label=f"simulado, D = {D}")
        perto = np.abs(ss - 0.5) < 0.07
        kappa[D] = np.polyfit(ss[perto], v[perto], 1)[0]
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].axvline(0.5, color="k", ls="--", lw=0.8)
    ax[0].set(title="1A. Velocidade da frente vs prestígio s\n(trava em s = 1/2; com D pequeno, trava numa faixa)",
              xlabel="s (prestígio da forma mutada)", ylabel="velocidade (células / t)")
    ax[0].legend()

    sint = np.linspace(0, 1, 200)
    ax[1].plot(sint, (2 * sint - 1) / ((A + 1) * (A + 2)), color="tab:red")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set(title=r"1B. Teoria: $\int_0^1 R\,dx = c\,(2s-1)/((a+1)(a+2))$",
              xlabel="s", ylabel="integral de R (sinal = sentido da frente)")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_velocidade_frente.png", dpi=130)
    print(f"[1] inclinação dv/ds perto de s=1/2: D=1 -> {kappa[1.0]:.2f}, "
          f"D=0.03 -> {kappa[0.03]:.2f} células/t por unidade de s")
    return kappa[1.0]


# --------------------- Parte 2: 1D, cada palavra trava na sua isoglossa
def parte2(D=1.0, n=110, h=0.1, T=700.0):
    nomes = list(PALAVRAS)
    linhas = np.array([PALAVRAS[k] for k in nomes], dtype=float)[:, None]
    i = np.arange(n)[None, :]
    s = np.clip(0.5 - BETA * (i - linhas), 0.02, 0.98)
    X = np.repeat(np.where(i < 6, 1.0, 0.0), len(nomes), axis=0)
    fun = lambda X: reacao(X, s) + D * lap1d(X)

    t = np.arange(0, T + h / 2, h)
    P = np.zeros((len(t), len(nomes)))
    for k in range(len(t)):
        P[k] = [frente(row) for row in X]
        X = rk4_passo(fun, X, h)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for w, nome in enumerate(nomes):
        cor = f"C{w}"
        ax[0].plot(t, P[:, w], color=cor, label=nome.split(" (")[0])
        ax[0].axhline(linhas[w, 0], color=cor, ls="--", lw=0.8)
        ax[1].plot(np.arange(n), X[w], color=cor, label=nome)
        ax[1].axvline(linhas[w, 0], color=cor, ls="--", lw=0.8)
        print(f"[2] {nome:36s} parou em {P[-1, w]:6.2f}  (previsto {linhas[w, 0]:.0f})")
    ax[0].set(title="2A. Posição da isoglossa no tempo\n(tracejado = previsão s(i*) = 1/2)",
              xlabel="t", ylabel="célula (sul → norte)")
    ax[0].legend(fontsize=8)
    ax[1].set(title="2B. Perfis finais: fração que usa a forma mutada",
              xlabel="célula (sul → norte)", ylabel="x")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_isoglossas_1d.png", dpi=130)


# ------------------------------- Parte 3: 2D, o leque renano estilizado
def parte3(D=1.0, ni=100, nj=60, h=0.2, T=900.0, i_c=60):
    nomes = list(PALAVRAS)
    desloc = np.array([PALAVRAS[k] - PALAVRAS[nomes[2]] for k in nomes], dtype=float)
    desloc = desloc * 1.6  # abre mais o leque no oeste
    j = np.arange(nj)
    abertura = 0.15 + 0.85 * (1 - j / (nj - 1))   # 1 no oeste (Reno), ~0 no leste
    linha = i_c + desloc[:, None] * abertura[None, :]          # (palavra, j)
    I = np.arange(ni)[None, :, None]
    s = np.clip(0.5 - BETA * (I - linha[:, None, :]), 0.02, 0.98)
    X = np.zeros((len(nomes), ni, nj))
    X[:, :6, :] = 1.0
    fun = lambda X: reacao(X, s) + D * lap2d(X)
    for _ in range(int(T / h)):
        X = rk4_passo(fun, X, h)

    fig, ax = plt.subplots(figsize=(7.5, 7))
    contagem = (X > 0.5).sum(axis=0)
    im = ax.imshow(contagem, origin="lower", cmap="YlOrBr", aspect="auto",
                   extent=[0, nj, 0, ni], vmin=0, vmax=len(nomes))
    for w, nome in enumerate(nomes):
        ax.contour(np.arange(nj) + 0.5, np.arange(ni) + 0.5, X[w], levels=[0.5],
                   colors=f"C{w}", linewidths=2)
        ax.plot(j + 0.5, linha[w], color=f"C{w}", ls=":", lw=1)
        ax.text(1, linha[w, 0] + 1.2, nome.split(" (")[0], color=f"C{w}",
                fontsize=9, weight="bold")
    fig.colorbar(im, ax=ax, label="nº de palavras com a forma mutada")
    ax.set(title="3. Leque renano estilizado\n(linhas cheias = isoglossas simuladas; pontilhado = previsão)",
           xlabel="oeste (Reno)  →  leste", ylabel="sul (Alpes)  →  norte")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_leque_renano_2d.png", dpi=130)
    print("[3] mapa 2D salvo")


# -------- Parte 4: controlar ONDE a isoglossa para (entrada = campanha de prestígio)
def parte4(kappa_real, D=1.0, n=110, h=0.1, T=900.0):
    i_nat = PALAVRAS["machen / maken (linha de Benrath)"]
    i = np.arange(n)
    s_base = 0.5 - BETA * (i - i_nat)
    U_MAX = 0.15

    def p_ref(t):
        return 48.0 if t < 450 else 66.0

    # o controlador usa um modelo reduzido ERRADO de propósito:
    #   dp/dt ~ kappa * (u - beta (p - i*))     com  i*_hat = 54 (real 58), kappa_hat = 1.0
    i_hat, kappa_hat, beta_hat = 54.0, 1.0, BETA

    def lei_lin(p, t, k=0.05):
        return beta_hat * (p - i_hat) - (k / kappa_hat) * (p - p_ref(t))

    def lei_smc(p, t, K=0.12, phi=0.3):
        return beta_hat * (p - i_hat) - K * np.clip((p - p_ref(t)) / phi, -1, 1)

    casos = {"malha aberta (u = 0)": lambda p, t: 0.0,
             "linearização (modelo errado)": lei_lin,
             "sliding mode (modelo errado)": lei_smc}
    t = np.arange(0, T + h / 2, h)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for nome, lei in casos.items():
        x = np.where(i < i_nat, 1.0, 0.0)
        P, U = np.zeros(len(t)), np.zeros(len(t))
        for k, tk in enumerate(t):
            P[k] = frente(x)
            U[k] = np.clip(lei(P[k], tk), -U_MAX, U_MAX)
            s = np.clip(s_base + U[k], 0.02, 0.98)
            x = rk4_passo(lambda x: reacao(x, s) + D * lap1d(x), x, h)
        ax[0].plot(t, P, label=nome)
        ax[1].plot(t, U, label=nome)
        if nome != "malha aberta (u = 0)":
            e1 = P[t < 450][-1] - 48.0
            e2 = P[-1] - 66.0
            print(f"[4] {nome:30s} erro final: trecho 1 = {e1:+.2f}, trecho 2 = {e2:+.2f} células")
    ax[0].plot(t, [p_ref(tk) for tk in t], "k--", lw=0.8, label="referência")
    ax[0].set(title="4A. Posição da linha machen/maken\n(entrada: campanha de prestígio u(t))",
              xlabel="t", ylabel="célula (sul → norte)")
    ax[0].legend(fontsize=8)
    ax[1].set(title=f"4B. Esforço u(t), saturado em ±{U_MAX}", xlabel="t", ylabel="u")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_controle_isoglossa.png", dpi=130)
    print(f"[4] (o controlador supõe kappa = {kappa_hat}; o real medido na parte 1 é {kappa_real:.2f})")


if __name__ == "__main__":
    kappa = parte1()
    parte2()
    parte3()
    parte4(kappa)
    print("Figuras salvas em", OUT)
