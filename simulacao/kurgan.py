"""
ABERTURA do trabalho: hipótese de Kurgan (estepe) x hipótese da Anatólia.

Duas camadas acopladas numa grade 2D da Eurásia (mapa ESTILIZADO, ver mapa_eurasia.py):
    população migrante  n:  dn/dt = div(D grad n) + r n (1 - n/K)              (Fisher-KPP)
    língua indo-europeia x: dx/dt = div(D grad x) + R(x; s(n))                 (Abrams-Strogatz)
    prestígio  s(n) = S_MAX * n / (n + N_MEIA)  -> poucos migrantes já dão prestígio > 1/2

Cada hipótese muda: o ponto e a data de origem, a mobilidade D e onde ela é alta
(pastores a cavalo andam bem na estepe; agricultores, não).

IDENTIFICAÇÃO: para cada hipótese, procura o D e a data de origem que melhor reproduzem
as datas de chegada observadas (mínimos quadrados). Se nenhum parâmetro encaixa, o
problema é a hipótese, não a sintonia.

As datas "observadas" são APROXIMADAS (ordem de grandeza da literatura de arqueologia e
DNA antigo) e servem só para a demonstração. Confira em Anthony (2007) e Haak et al. (2015)
antes de usar como dado. Rode:  python kurgan.py   -> figK1..figK3 na mesma pasta.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mapa_eurasia as M

OUT = Path(__file__).resolve().parent
A, C_LING, R_POP = 1.31, 0.05, 0.025      # expoente, ritmo da troca de língua (1/ano), crescimento (1/ano)
S_MAX, N_MEIA = 0.9, 0.08
DT_MAX, ANO_FINAL = 2.0, -1000.0          # passo máximo (anos); simula até 1000 a.C.

# local: (lon, lat, data observada aproximada; negativo = a.C.)
SITIOS = {
    "Altai (Afanasievo)":           (87, 50, -3000),
    "Hungria (Yamnaya)":            (19, 47, -3000),
    "Alemanha (cerâmica cordada)":  (11, 51, -2850),
    "Dinamarca":                    (9, 56, -2800),
    "Ibéria":                       (-4, 40, -2300),
    "Grécia":                       (22, 39, -2200),
    "Punjab (indo-ariano)":         (73, 31, -1700),
}

HIPOTESES = {
    "Kurgan (estepe)": dict(
        origem=(45, 48),
        fator=lambda: np.where(M.ESTEPE_M, 2.0, 1.0) * np.where(M.MONTANHA, 0.1, 1.0)
        * np.where(M.DESERTO, 0.3, 1.0) * np.where(M.NORTE_FLORESTA, 0.5, 1.0),
        # capacidade de migrantes (fração da população local), estilizada:
        # fora das zonas de contato, quase nenhum migrante: s(n) < 1/2 e a língua NÃO muda
        K=lambda: np.select([M.ESTEPE_M, (M.LAT2 > 47) & (M.LON2 < 40),
                             (M.LAT2 > 38) & (M.LON2 < 5),
                             (M.LAT2 > 36) & (M.LAT2 < 46) & (M.LON2 > 5) & (M.LON2 < 30),
                             (M.LAT2 > 25) & (M.LAT2 < 42) & (M.LON2 > 52)],
                            [0.9, 0.7, 0.4, 0.2, 0.2], 0.03),
        D_grade=np.geomspace(30, 1500, 14), janela=(-4500, -3500)),
    "Anatólia (agricultura)": dict(
        origem=(33, 38),
        fator=lambda: np.where(M.ESTEPE_M, 0.4, 1.0) * np.where(M.MONTANHA, 0.1, 1.0)
        * np.where(M.DESERTO, 0.1, 1.0) * np.where(M.NORTE_FLORESTA, 0.4, 1.0),
        # Renfrew: o indo-europeu viaja com os agricultores para a Europa e para o Irã/Índia
        K=lambda: np.select([(M.LAT2 > 35) & (M.LON2 < 45),
                             (M.LAT2 > 25) & (M.LAT2 < 42) & (M.LON2 > 45)], [0.8, 0.8], 0.03),
        D_grade=np.geomspace(5, 1000, 14), janela=(-7500, -6500)),
}


# ------------------------------------------------------------------ dinâmica
def faces(Dc):
    """Coeficientes nas faces (média harmônica: zero se um lado é mar)."""
    def harm(a, b):
        return np.where((a > 0) & (b > 0), 2 * a * b / np.maximum(a + b, 1e-12), 0.0)
    return harm(Dc[:, 1:], Dc[:, :-1]), harm(Dc[1:, :], Dc[:-1, :])


def divergente(u, Dx, Dy):
    fx = Dx * (u[:, 1:] - u[:, :-1])
    fy = Dy * (u[1:, :] - u[:-1, :])
    out = np.zeros_like(u)
    out[:, :-1] += fx
    out[:, 1:] -= fx
    out[:-1, :] += fy
    out[1:, :] -= fy
    return out


def reacao_lingua(x, s):
    x = np.clip(x, 1e-9, 1 - 1e-9)
    return C_LING * ((1 - x) * x ** A * s - x * (1 - x) ** A * (1 - s))


def horizonte(hip):
    """Anos de simulação: da origem mais antiga da janela até ANO_FINAL (+ folga)."""
    return ANO_FINAL - HIPOTESES[hip]["janela"][0] + 500.0


def simular(hip, D_km2, guardar=False, duracao=None):
    """Roda a hipótese com mobilidade base D (km²/ano). Devolve o tempo de chegada
    (anos desde a origem) em cada célula, e opcionalmente os campos finais."""
    h = HIPOTESES[hip]
    Dc = D_km2 / M.KM_POR_CELULA ** 2 * h["fator"]() * M.TERRA
    dt_passo = min(DT_MAX, 0.2 / Dc.max())       # Euler explícito: estabilidade exige dt < 1/(4D)
    duracao = horizonte(hip) if duracao is None else duracao
    Dx, Dy = faces(Dc)
    K = h["K"]() * M.TERRA
    n = np.zeros(M.TERRA.shape)
    x = np.zeros(M.TERRA.shape)
    # núcleo inicial: um disco de ~5 células (~450 km). Num sistema biestável um núcleo
    # pequeno demais some por difusão (núcleo crítico), ainda mais com D grande.
    i0, j0 = M.celula(*h["origem"])
    ii, jj = np.indices(M.TERRA.shape)
    nucleo = ((ii - i0) ** 2 + (jj - j0) ** 2 <= 25) & M.TERRA
    n[nucleo] = K[nucleo]
    x[nucleo] = 1.0
    chegada = np.full(M.TERRA.shape, np.nan)
    t = 0.0
    while t < duracao:
        s = S_MAX * n / (n + N_MEIA)
        dn = divergente(n, Dx, Dy) + R_POP * n * (1 - n / np.maximum(K, 1e-9))
        dx = divergente(x, Dx, Dy) + reacao_lingua(x, s)
        n = np.clip(n + dt_passo * dn, 0, 1) * M.TERRA
        x = np.clip(x + dt_passo * dx, 0, 1) * M.TERRA
        t += dt_passo
        novo = np.isnan(chegada) & (x > 0.5)
        chegada[novo] = t
    if guardar:
        return chegada, n, x
    return chegada


def chegadas_nos_sitios(chegada, hip):
    """Tempo de chegada em cada sítio; onde a língua não chega, penaliza com o horizonte."""
    dt, chegou = [], []
    for lon, lat, _ in SITIOS.values():
        v = chegada[M.celula(lon, lat)]
        chegou.append(not np.isnan(v))
        dt.append(horizonte(hip) + 1000 if np.isnan(v) else v)
    return np.array(dt), np.array(chegou)


def identificar(hip):
    """Mínimos quadrados em (D, t0). Para D fixo, o t0 ótimo é a média dos resíduos.
    A hipótese fixa QUANDO começou, então t0 só varia dentro da janela dela."""
    obs = np.array([v[2] for v in SITIOS.values()], dtype=float)
    melhor, curva, livres = None, [], []
    for D in HIPOTESES[hip]["D_grade"]:
        dt, chegou = chegadas_nos_sitios(simular(hip, D), hip)
        t0_livre = np.mean(obs - dt)
        t0 = float(np.clip(t0_livre, *HIPOTESES[hip]["janela"]))
        rmse = np.sqrt(np.mean((obs - (t0 + dt)) ** 2))
        curva.append(rmse)
        livres.append(np.sqrt(np.mean((obs - (t0_livre + dt)) ** 2)))
        if melhor is None or rmse < melhor["rmse"]:
            melhor = dict(D=D, t0=t0, rmse=rmse, pred=t0 + dt, chegou=chegou)
    melhor["curva"] = np.array(curva)
    melhor["rmse_livre_min"] = min(livres)
    return melhor


def ano(v):
    return f"{-v:.0f} a.C." if v < 0 else f"{v:.0f} d.C."


# ------------------------------------------------------------------ figuras
def mapa_base(ax):
    fundo = np.where(M.TERRA, np.where(M.MONTANHA, 0.55, 0.85), np.nan)
    ax.imshow(np.where(M.TERRA, np.nan, 1.0), origin="lower", extent=[-10, 90, 20, 65],
              cmap="Blues", vmin=0, vmax=3)
    ax.imshow(fundo, origin="lower", extent=[-10, 90, 20, 65], cmap="gray", vmin=0, vmax=1)
    ax.set(xlim=(-10, 90), ylim=(20, 65), xlabel="longitude", ylabel="latitude")


def main():
    resultados = {}
    for hip in HIPOTESES:
        resultados[hip] = identificar(hip)
        r = resultados[hip]
        print(f"[ID] {hip:24s} D = {r['D']:6.1f} km²/ano, origem em {ano(r['t0'])}, "
              f"RMSE = {r['rmse']:5.0f} anos  (com a data de origem livre: {r['rmse_livre_min']:.0f})")

    # K1: mapas de chegada com isócronas, para os parâmetros identificados
    fig, axs = plt.subplots(2, 1, figsize=(11, 10.5))
    for ax, hip in zip(axs, HIPOTESES):
        r = resultados[hip]
        chegada, _, _ = simular(hip, r["D"], guardar=True)
        data = r["t0"] + chegada
        mapa_base(ax)
        im = ax.imshow(np.where(M.TERRA, data, np.nan), origin="lower",
                       extent=[-10, 90, 20, 65], cmap="viridis_r", alpha=0.85,
                       vmin=-7000, vmax=-1000)
        cs = ax.contour(M.LON, M.LAT, data, levels=np.arange(-7000, -999, 500),
                        colors="k", linewidths=0.5)
        ax.clabel(cs, fmt=lambda v: f"{-v:.0f}", fontsize=6)
        for (nome, (lon, lat, obs)), pred, ok in zip(SITIOS.items(), r["pred"], r["chegou"]):
            ax.plot(lon, lat, "o" if ok else "x", color="red", ms=6)
            mod = f"mod {-pred:.0f}" if ok else "não chega"
            ax.text(lon - 9 if lon > 80 else lon + 0.8, lat + 0.6,
                    f"{nome.split(' (')[0]}\nobs {-obs}, {mod}", fontsize=7, color="darkred")
        ax.plot(*HIPOTESES[hip]["origem"], "*", color="yellow", ms=16, mec="k")
        ax.set_title(f"{hip}: chegada do indo-europeu\n"
                     f"melhor ajuste: origem {ano(r['t0'])}, D = {r['D']:.0f} km²/ano, "
                     f"RMSE {r['rmse']:.0f} anos", fontsize=11)
        fig.colorbar(im, ax=ax, label="ano (negativo = a.C.)", shrink=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "figK1_mapas_chegada.png", dpi=120)

    # K2: identificação — observado x modelo, e RMSE em função de D
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    obs = np.array([v[2] for v in SITIOS.values()])
    for hip, cor in zip(HIPOTESES, ["tab:red", "tab:blue"]):
        r = resultados[hip]
        ok = r["chegou"]
        ax[0].plot(-obs[ok], -r["pred"][ok], "o", color=cor, label=f"{hip} (RMSE {r['rmse']:.0f})")
        if (~ok).any():
            ax[0].plot(-obs[~ok], np.full((~ok).sum(), 900), "x", color=cor, ms=9,
                       label="não chega (marcado no topo)")
        ax[1].semilogx(HIPOTESES[hip]["D_grade"], r["curva"], "o-", color=cor, label=hip)
    for nome, o in zip(SITIOS, obs):
        ax[0].annotate(nome.split(" (")[0], (-o, -o), fontsize=7, xytext=(4, -10),
                       textcoords="offset points", color="gray")
    lim = [800, 7500]
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set(xlim=lim, ylim=lim, xlabel="observado (anos a.C.)", ylabel="modelo (anos a.C.)",
              title="K2a. Datas de chegada: modelo x observado")
    ax[0].invert_xaxis()
    ax[0].invert_yaxis()
    ax[0].legend(fontsize=8)
    ax[1].set(xlabel="mobilidade base D (km²/ano)", ylabel="RMSE (anos)",
              title="K2b. Identificação: erro mínimo possível de cada hipótese")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "figK2_identificacao.png", dpi=120)

    # K3: genes x língua no cenário Kurgan (ao fim da simulação)
    r = resultados["Kurgan (estepe)"]
    _, n, x = simular("Kurgan (estepe)", r["D"], guardar=True, duracao=ANO_FINAL - r["t0"])
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    for axi, campo, tit, cmap in [(ax[0], n, "K3a. Fração de ancestralidade migrante (genes)", "Oranges"),
                                  (ax[1], x, "K3b. Fração que fala indo-europeu (língua)", "Greens")]:
        mapa_base(axi)
        im = axi.imshow(np.where(M.TERRA, campo, np.nan), origin="lower",
                        extent=[-10, 90, 20, 65], cmap=cmap, vmin=0, vmax=1, alpha=0.9)
        fig.colorbar(im, ax=axi, shrink=0.8)
        axi.set_title(tit)
    fig.suptitle(f"Hipótese de Kurgan em {ano(ANO_FINAL)}: onde chegam poucos migrantes (Grécia, Punjab)\n"
                 "a língua muda mesmo assim, porque s(n) > 1/2; onde quase não chegam, a frente trava")
    fig.tight_layout()
    fig.savefig(OUT / "figK3_genes_x_lingua.png", dpi=120)
    print("Figuras salvas em", OUT)


if __name__ == "__main__":
    main()
