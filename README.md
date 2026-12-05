# Trabalho de Controle Não Linear — Dinâmica de expansão de línguas (indo-europeu)

## 0. A tese do trabalho (decida isso primeiro)

> **Planta:** modelo de competição de línguas de Abrams–Strogatz (escalar) e sua versão em rede com difusão.
> **Entrada:** status/prestígio `s(t) ∈ [0,1]` (política linguística, ensino, mídia), com **saturação**.
> **Problema:** com `a > 1` o equilíbrio de coexistência é **instável** (uma língua sempre morre).
> **Objetivo de controle:** estabilizar a coexistência `x → x_ref` e, na rede, conter a frente de onda numa região, com robustez à incerteza do parâmetro `a`.

O indo-europeu é a **motivação** (frente de onda saindo da estepe); a nota vem da análise e da síntese de controle. É isso que tira o trabalho do "forçado": "estabilizar um equilíbrio instável com entrada saturada e parâmetro incerto" é um problema clássico de controle.

### Correções ao material do Gemini (cuidado ao copiar)
1. Velocidade de Fisher-KPP: é `c = 2·√(D·r)`; a raiz sumiu no PDF.
2. Abrams–Strogatz original: `P_yx = c·x^a·s` e `P_xy = c·(1−x)^a·(1−s)`. A probabilidade de migrar para X depende da fração de falantes **de X** (`x`), e não de `y`, e o status entra como `s` e `1−s`, não como `(s_x/s_y)^α`.
3. Abrams–Strogatz com difusão **não** é Fisher-KPP: com `a > 1` ele é **biestável** (tipo Nagumo / Allen–Cahn). A velocidade da frente não é `2√(Dr)`; ela depende de `s` e pode ser **zero ou negativa**. Isso é um ponto forte para discutir no trabalho.

---

## 1. Trilha de estudo (em ordem)

| # | Tema | O que precisa saber fazer | Onde estudar |
|---|------|---------------------------|--------------|
| 1 | Sistemas 1D e retrato de fase | Achar equilíbrios, sinal de `f'(x*)`, desenhar a reta de fase | Strogatz, *Nonlinear Dynamics and Chaos*, cap. 2 |
| 2 | Bifurcações | Sela-nó, transcrítica e forquilha; diagrama de bifurcação em `s` e em `a` | Strogatz, cap. 3 |
| 3 | Modelo de Abrams–Strogatz | Deduzir o modelo, os equilíbrios `0`, `1` e `x*`, e a estabilidade em função de `a` | Abrams & Strogatz, *Nature* 424 (2003), "Modelling the dynamics of language death" (1 página) |
| 4 | Estabilidade de Lyapunov | Método indireto (Jacobiana) e direto (`V`, `V̇`), LaSalle, região de atração | Khalil, *Nonlinear Systems*, cap. 4; Slotine & Li, cap. 3 |
| 5 | Linearização por realimentação | Sistema afim `ẋ = f(x)+g(x)u`, lei `u = (v−f)/g`, efeito da saturação | Slotine & Li, cap. 6; Khalil, cap. 13 |
| 6 | Controle por modos deslizantes | Superfície, condição de alcançabilidade, chattering e camada-limite, robustez a `a` incerto | Slotine & Li, cap. 7 |
| 7 | Reação–difusão e ondas viajantes | Método das linhas (EDP → EDOs), Laplaciano discreto, frente KPP vs. biestável | Murray, *Mathematical Biology I*, caps. 11–13 |
| 8 | (opcional) Estimação de estado | Observabilidade quando só algumas regiões são medidas; EKF | Simon, *Optimal State Estimation*, cap. 13 |
| 9 | (opcional) Contexto histórico | Hipótese das Kurgan/estepe vs. Anatólia; uma ou duas fontes para a introdução | Anthony, *The Horse, the Wheel, and Language*; Haak et al., *Nature* (2015) |

Para um trabalho bom bastam os itens 1 a 7. O 8 é um diferencial; o 9 entra só na introdução.

---

## 2. As contas que você precisa fazer à mão (o núcleo do relatório)

Modelo: `ẋ = c[(1−x)x^a s − x(1−x)^a(1−s)]`

1. **Forma afim no controle:** `ẋ = f(x) + g(x)s`, com `f = −c·x(1−x)^a` e `g = c[(1−x)x^a + x(1−x)^a] > 0` em `(0,1)`.
2. **Equilíbrios:** `x=0`, `x=1` e `x* = r/(1+r)`, com `r = ((1−s)/s)^{1/(a−1)}`.
3. **Estabilidade (Jacobiana):** mostrar que para `a > 1` os pontos 0 e 1 são estáveis e `x*` é instável (biestabilidade); para `a < 1`, vale o inverso (coexistência estável). `a = 1` é o ponto de bifurcação.
4. **Lei por linearização:** `s = sat( (−k(x−x_ref) − f(x)) / g(x) )`. Com `V = ½e²`, `V̇ = −k·e²` fora da saturação. Discutir o conjunto em que a saturação não ativa (região de atração garantida).
5. **Sliding mode:** `σ = e`, `v = −k·e − η·sat(e/φ)`. Mostrar `σσ̇ ≤ −η|σ|` mesmo com `â ≠ a`, sob um limite no erro de modelagem.
6. **Status de equilíbrio necessário:** `s_eq(x_ref) = −f(x_ref)/g(x_ref)` (é o valor em que o controle assenta; na simulação, ≈ 0.55 para `x_ref = 0.35`).

---

## 3. Como montar a simulação (já começada em `simulacao/ae_controle.py`)

Rodar: `python simulacao/ae_controle.py` (só precisa de numpy e matplotlib).

| Parte | Figura | O que mostra | Resultado atual |
|-------|--------|--------------|-----------------|
| A | `figA_malha_aberta.png` | Reta de fase para `a = 0.8 / 1 / 1.31`, diagrama de bifurcação `x*(s)` e trajetórias biestáveis | `x* = 0.5` instável com `a = 1.31` |
| B | `figB_malha_fechada.png` | Malha aberta vs. linearização vs. sliding mode, com `â = 1.15` (o real é 1.31) e saturação | Linearização: erro de regime −0.011; SMC: −0.0006 |
| C | `figC_rede_espacial.png` | 80 células, frente saindo da esquerda; o controle atua **só** nas células 50–61 | Frente a ≈ 0.21 células/t; região mantida em 0.30 (sem controle, iria a 0.97) |

### Próximos passos na simulação (o que transforma esqueleto em trabalho)
1. **Varredura de parâmetros:** diagrama de bifurcação em `a` (de 0.6 a 1.6) e mapa da velocidade da frente vs. `s` e `D`. Achar o `s` em que a frente **para** (velocidade 0), que é o análogo de "pinning" de onda biestável.
2. **Região de atração com saturação:** para cada `x0`, verificar se o controle saturado ainda converge. Plotar a região garantida.
3. **Achado da Parte C para discutir:** a região mantida em `x = 0.30` acaba **semeando** o indo-europeu nas células vizinhas, porque com `s = 0.62` o limiar instável é `x* ≈ 0.17`, e 0.30 fica acima dele. A frente atravessa ao redor. Pergunta de pesquisa: qual `x_ref` e qual tamanho de região bloqueiam a frente? Isso é ótimo para a discussão.
4. **Robustez:** tabela de erro de regime e esforço `∫|s − s_eq|dt` para vários `â`, com ruído de medição em `x`.
5. **(Diferencial) Medição parcial:** medir só algumas células e estimar o resto com EKF sobre o modelo discretizado.
6. **(Diferencial) 2D:** malha 2D com uma máscara da Eurásia (terra = 1, mar = 0) para reproduzir o mapa do PDF visualmente.

---

## 4. Estrutura sugerida do relatório

1. Introdução e motivação (indo-europeu, frente de onda; 1 página)
2. Modelagem: Abrams–Strogatz, forma afim, extensão em rede com difusão
3. Análise em malha aberta: equilíbrios, Jacobiana, bifurcação em `a` e `s`, Lyapunov
4. Síntese de controle: linearização por realimentação e sliding mode, com prova de estabilidade e efeito da saturação
5. Extensão espacial: frente biestável, controle localizado, bloqueio da frente
6. Resultados de simulação (as figuras A/B/C mais as varreduras)
7. Discussão: limites do modelo (homogeneidade, bilinguismo ausente, `s` como "entrada" é uma abstração) e conclusão

## 5. Cronograma (ajuste ao seu prazo)

- **Semana 1:** itens 1–3 da trilha. Refazer à mão as contas 1–3 da seção 2. Rodar e entender a Parte A.
- **Semana 2:** itens 4–6. Provas das contas 4–5. Ajustar a Parte B e fazer a tabela de robustez.
- **Semana 3:** item 7. Parte C mais as varreduras (próximos passos 1–3).
- **Semana 4:** escrever o relatório e, se sobrar tempo, fazer um diferencial (EKF ou 2D).
