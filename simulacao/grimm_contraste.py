"""
Lei de Grimm x segunda mutação consonantal: a frente que NÃO para e a que para.

Mesmo modelo (Abrams-Strogatz + difusão em 1D), só muda o prestígio s(i):
  * Grimm (1ª mutação, proto-germânico, ~1º milênio a.C.: pater -> father):
      s = 0,6 em todo o domínio  ->  a frente varre tudo; a mudança se completa
      e vira a marca de um ramo inteiro.
  * 2ª mutação (alto-alemão, ~séc. VI-VIII d.C.: maken -> machen):
      s(i) = 1/2 - beta (i - i*)  ->  a frente trava em i*, onde s = 1/2,
      e deixa uma isoglossa (é essa linha que o ato 2 controla).

Rode:  python grimm_contraste.py   (~5 s)  -> figG_grimm_x_segunda.png
"""
import matplotlib.pyplot as plt
import numpy as np

from mutacao_consonantal import BETA, OUT, frente, lap1d, reacao, rk4_passo

N, D, H, T = 100, 1.0, 0.1, 320.0
I_TRAVA = 58
INSTANTES = [0, 40, 80, 120, 160, 200, 240, 280, 320]


def rodar(s):
    i = np.arange(N)
    x = np.where(i < 8, 1.0, 0.0)
    perfis, posicoes, tempos = {}, [], []
    passos = int(round(T / H))
    for k in range(passos + 1):
        t = k * H
        if any(abs(t - ti) < H / 2 for ti in INSTANTES):
            perfis[round(t)] = x.copy()
        if k % 10 == 0:
            tempos.append(t)
            posicoes.append(frente(x))
        x = rk4_passo(lambda x: reacao(x, s) + D * lap1d(x), x, H)
    return perfis, np.array(tempos), np.array(posicoes)


def main():
    i = np.arange(N)
    casos = {
        "Lei de Grimm: s = 0,6 em todo lugar\na frente não para (a mudança se completa)":
            np.full(N, 0.6),
        "2ª mutação: s cai rumo ao norte\na frente trava onde s = 1/2 (isoglossa)":
            np.clip(0.5 - BETA * (i - I_TRAVA), 0.02, 0.98),
    }
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    cmap = plt.get_cmap("Blues")
    for j, (titulo, s) in enumerate(casos.items()):
        perfis, tempos, pos = rodar(s)
        for m, (t, x) in enumerate(perfis.items()):
            ax[j].plot(i, x, color=cmap(0.3 + 0.7 * m / (len(perfis) - 1)), lw=1.4)
        ax[j].set(title=titulo, xlabel="posição (sul → norte)\ncurvas a cada Δt = 40 (mais escuro = mais tarde)", ylabel="x = fração com a forma nova",
                  ylim=(-0.03, 1.05))
        if j == 1:
            ax[j].axvline(I_TRAVA, color="C3", ls="--", lw=1)
            ax[j].text(I_TRAVA + 1.5, 0.85, "s = 1/2", color="C3")
        ax[2].plot(tempos, pos, lw=2, label="Grimm (s = 0,6)" if j == 0 else "2ª mutação (s cai)")
    ax[2].axhline(I_TRAVA, color="C3", ls="--", lw=1)
    ax[2].set(title="Posição da frente no tempo", xlabel="t", ylabel="frente (célula)", ylim=(0, N + 2))
    ax[2].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "figG_grimm_x_segunda.png", dpi=130)
    print("figG_grimm_x_segunda.png salva")


if __name__ == "__main__":
    main()
