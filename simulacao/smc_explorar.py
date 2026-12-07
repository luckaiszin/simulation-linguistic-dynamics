"""
Explorando o SLIDING MODE no controle da isoglossa machen/maken.

Planta (a mesma da parte 4 de mutacao_consonantal.py):
    Abrams-Strogatz + difusão em 1D, prestígio s(i) = 1/2 - beta (i - i*) + u(t)
    saída medida: p(t) = posição da frente (onde x cruza 0,5)

O controlador usa o modelo reduzido ERRADO  dp/dt = kappa [u - beta (p - i_hat)]
com i_hat = 54 (o real é i* = 58). A incerteza que ele precisa vencer é
    Delta = beta (i* - i_hat) = 0,012 * 4 = 0,048.

Lei:  u = beta (p - i_hat) - K sat(e / phi),   e = p - p_ref

Teoria (exercícios 5 e 6.2):
  * se K > Delta, o erro entra na camada-limite e para em  e = phi * Delta / K
  * se K < Delta, o chaveamento não vence a incerteza: a linha escapa
  * phi -> 0 deixa o erro menor, mas o controle começa a chavear (chattering)

Rode:  python smc_explorar.py   (~1 min)  -> figS1, figS2, figS3 nesta pasta.
"""
import time

import matplotlib.pyplot as plt
import numpy as np

from mutacao_consonantal import BETA, OUT, PALAVRAS, frente, lap1d, reacao, rk4_passo

I_REAL = PALAVRAS["machen / maken (linha de Benrath)"]   # 58
I_HAT = 54.0
DELTA = BETA * (I_REAL - I_HAT)                          # 0,048
U_MAX = 0.15
D, N, H = 1.0, 110, 0.1
T, T_DEGRAU = 800.0, 400.0
REF1, REF2 = 48.0, 66.0


def p_ref(t):
    return REF1 if t < T_DEGRAU else REF2


def simular(K, phi):
    """Roda a EDP com a lei de sliding mode; devolve t, p(t), u(t)."""
    i = np.arange(N)
    s_base = 0.5 - BETA * (i - I_REAL)
    t = np.arange(0, T + H / 2, H)
    x = np.where(i < I_REAL, 1.0, 0.0)
    P, U = np.zeros(len(t)), np.zeros(len(t))
    for k, tk in enumerate(t):
        P[k] = frente(x)
        e = P[k] - p_ref(tk)
        U[k] = np.clip(BETA * (P[k] - I_HAT) - K * np.clip(e / phi, -1, 1), -U_MAX, U_MAX)
        s = np.clip(s_base + U[k], 0.02, 0.98)
        x = rk4_passo(lambda x: reacao(x, s) + D * lap1d(x), x, H)
    return t, P, U


def medidas(t, P, U):
    """Erro médio no fim de cada patamar e 'nervosismo' do controle."""
    fim1 = (t > T_DEGRAU - 60) & (t < T_DEGRAU)
    fim2 = t > T - 60
    e1 = np.mean(P[fim1] - REF1)
    e2 = np.mean(P[fim2] - REF2)
    # variação total de u por unidade de tempo, no fim do 2º patamar
    chatter = np.sum(np.abs(np.diff(U[fim2]))) / 60.0
    return e1, e2, chatter


def previsto(K, phi):
    return phi * DELTA / K if K > DELTA else np.nan


def painel(ax_p, ax_u, resultados, titulo, rotulo):
    for k, (chave, (t, P, U)) in enumerate(resultados.items()):
        ax_p.plot(t, P, lw=1.1, label=rotulo(chave))
        # zorder decrescente: um u que chaveia muito não esconde os outros
        ax_u.plot(t, U, lw=0.9, label=rotulo(chave), zorder=10 - k)
    ax_p.plot(t, [p_ref(tk) for tk in t], "k--", lw=0.8, label="referência")
    ax_p.set(title=f"{titulo}\nposição da linha machen/maken", xlabel="t",
             ylabel="célula (sul → norte)")
    ax_u.set(title=f"esforço u(t) (saturado em ±{U_MAX})", xlabel="t", ylabel="u")
    ax_p.legend(fontsize=8)


def main():
    t0 = time.time()
    print(f"Incerteza que o controle precisa vencer: Delta = {DELTA:.3f}\n")

    # ---------- Experimento 1: varia phi (camada-limite), K fixo
    K_fixo = 0.12
    phis = [1.0, 0.3, 0.03, 0.001]
    res_phi = {phi: simular(K_fixo, phi) for phi in phis}

    # ---------- Experimento 2: varia K, phi fixo
    phi_fixo = 0.3
    Ks = [0.03, 0.04, 0.06, 0.12]
    res_K = {K: simular(K, phi_fixo) for K in Ks}

    print(f"{'caso':22s} {'erro previsto':>14s} {'erro patamar 1':>15s} "
          f"{'erro patamar 2':>15s} {'chattering':>11s}")
    linhas = []
    for phi, r in res_phi.items():
        e1, e2, ch = medidas(*r)
        linhas.append(("phi", phi, K_fixo, e1, e2, ch))
        print(f"K={K_fixo:<5} phi={phi:<8} {previsto(K_fixo, phi):14.3f} {e1:+15.3f} {e2:+15.3f} {ch:11.4f}")
    for K, r in res_K.items():
        e1, e2, ch = medidas(*r)
        linhas.append(("K", phi_fixo, K, e1, e2, ch))
        prev = previsto(K, phi_fixo)
        txt = f"{prev:14.3f}" if np.isfinite(prev) else f"{'K < Delta':>14s}"
        print(f"K={K:<5} phi={phi_fixo:<8} {txt} {e1:+15.3f} {e2:+15.3f} {ch:11.4f}")

    # ---------- Figura S1: efeito de phi
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    painel(ax[0, 0], ax[0, 1], res_phi, f"S1. Camada-limite phi (K = {K_fixo})",
           lambda phi: f"phi = {phi}")
    # zoom no 2º patamar: onde aparece o chattering
    zoom = slice(int((T - 40) / H), None)
    for phi, (t, P, U) in res_phi.items():
        ax[1, 0].plot(t[zoom], P[zoom] - REF2, lw=1.0, label=f"phi = {phi}")
        ax[1, 1].plot(t[zoom], U[zoom], lw=1.0, label=f"phi = {phi}", zorder=10 - phis.index(phi))
    ax[1, 0].axhline(0, color="k", lw=0.6)
    ax[1, 0].set(title="zoom: erro e = p - p_ref no fim\n(phi menor → erro menor)",
                 xlabel="t", ylabel="e (células)")
    ax[1, 1].set(title="zoom: u(t) no fim\n(phi pequeno → u chaveia: chattering)",
                 xlabel="t", ylabel="u")
    ax[1, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "figS1_camada_limite.png", dpi=130)

    # ---------- Figura S2: efeito de K
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    painel(ax[0], ax[1], res_K, f"S2. Ganho K (phi = {phi_fixo}); Delta = {DELTA:.3f}",
           lambda K: f"K = {K}" + ("  (K < Delta)" if K < DELTA else ""))
    fig.tight_layout()
    fig.savefig(OUT / "figS2_ganho_K.png", dpi=130)

    # ---------- Figura S3: teoria x simulação
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    phi_l = np.logspace(-3.2, 0.2, 100)
    ax[0].loglog(phi_l, phi_l * DELTA / K_fixo, "k-", lw=1, label="previsto: phi·Delta/K")
    e_phi = [abs(l[4]) for l in linhas if l[0] == "phi"]
    ax[0].loglog(phis, e_phi, "o", ms=7, label="simulação (patamar 2)")
    ax[0].set(title=f"S3a. Erro final × phi (K = {K_fixo})", xlabel="phi", ylabel="|erro| (células)")
    ax[0].legend(fontsize=8)
    ax[0].annotate("phi = 0,001: o chattering domina\n(o passo de tempo vira o limite)",
                   (1e-3, e_phi[-1]), (2e-3, 0.05), fontsize=8,
                   arrowprops=dict(arrowstyle="->", lw=0.7))
    ch_phi = [l[5] for l in linhas if l[0] == "phi"]
    ax[1].semilogx(phis, ch_phi, "o-", ms=7, color="C3")
    ax[1].set(title="S3b. Chattering × phi\n(variação total de u por unidade de tempo)",
              xlabel="phi", ylabel="chattering")
    fig.tight_layout()
    fig.savefig(OUT / "figS3_teoria_x_simulacao.png", dpi=130)

    print(f"\nFiguras figS1..figS3 salvas em {OUT}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
