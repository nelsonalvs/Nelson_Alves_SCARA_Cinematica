# Cinemática e controle por velocidade do SCARA (MuJoCo) — Projeto 2

Continuação da AB1: o mesmo SCARA RRPR de 4 GDL (medidas e limites do **Epson LS6-B602S**), na mesma
célula de embalagem (esteira → caixa de expedição). Agora com cinemática direta e inversa, jacobiana,
singularidades e manipulabilidade, e as juntas comandadas **em velocidade** por resolved-rate.

- Relatório: [`relatorio.pdf`](relatorio.pdf) (4 páginas)
- Diário de IA: [`IA.md`](IA.md)
- Vídeo: https://youtu.be/MfBo7Aa7jUk

## Simulador e versões

| Item | Versão |
|---|---|
| Simulador | MuJoCo 3.17.0 (pacote Python `mujoco`) |
| Python | 3.12 (testado no Windows 11) |
| Pacotes | `requirements.txt` (numpy, matplotlib, imageio, imageio-ffmpeg, pillow) |

## Como instalar

Na pasta do projeto (onde está este README):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Como rodar cada parte

Todos os comandos rodam a partir da pasta do projeto. Cada script imprime os números no terminal,
salva o gráfico em `figuras/` e os dados em `figuras/dados/` (CSV). `--video` grava também o clipe da
simulação usado no vídeo (`video/clipes/`).

| Parte | Comando | O que sai |
|---|---|---|
| A — fkine × simulador (13 poses) | `python testes/teste_fkine_simulador.py` | tabela de erros, `parteA_validacao_fkine.csv` |
| B — ida e volta da IK (N = 1000) | `python testes/teste_ida_volta_ik.py` | taxa de sucesso, erro máx, iterações, casos inválidos |
| B — múltiplas soluções | `python analises/parteB_solucoes_ik.py` | `parteB_solucoes.png` (4 soluções e a escolhida) |
| C — jacobiana × diferenças finitas | `python testes/teste_jacobiana.py` | erro máx contra DF e contra `mj_jacSite` |
| C — singularidades e manipulabilidade | `python analises/parteC_singularidades.py` | `parteC_mapa_w.png`, `parteC_elipses.png` |
| D — cenário 1 (reta trapezoidal) | `python cenarios/cenario1_reta.py` | `cenario1_tres_paineis.png`, `cenario1_mapa_w.png` |
| D — cenário 2 (singularidade, pinv × DLS) | `python cenarios/cenario2_singularidade.py` | `cenario2_comparacao.png` + três painéis de cada método |
| D — cenário 3 (pegar com a esteira andando) | `python cenarios/cenario3_esteira.py` | `cenario3_tres_paineis.png`, `cenario3_feedforward.png` |

Para ver a cena no visualizador do MuJoCo: `python -m mujoco.viewer --mjcf=simulacao/cena_velocidade.xml`.

## Organização

| Pasta / arquivo | Conteúdo |
|---|---|
| `cinematica/` | `robo.py` (medidas e limites), `fkine.py` (DH padrão), `ikine.py` (analítica + numérica), `jacobiana.py` (J 6×4, 4×4, w, κ, σmin) |
| `cenarios/` | `comum.py` (simulador, controlador resolved-rate, limites, registro, gravação), `cenario1/2/3_*.py`, `graficos.py` |
| `simulacao/` | `scara_ls6.xml` (robô), `celula_embalagem.xml` (cena), `atuadores_posicao.xml`, `atuadores_velocidade.xml`, `cena_posicao.xml`, `cena_velocidade.xml` |
| `testes/` | ida e volta da IK, jacobiana × diferenças finitas, fkine × simulador |
| `analises/` | soluções da IK, singularidades e manipulabilidade |
| `figuras/` | gráficos (PNG), imagens do robô simulado (`sim_*.jpg`) e dados (`figuras/dados/*.csv`) |
| `ia_evidencias/` | evidências dos episódios do `IA.md` (gráficos antes × depois e as contas à mão) |

## Modelo e convenções

- **Referencial**: o mundo do MuJoCo (origem no piso, z para cima); o eixo da J1 passa por x = y = 0.
- **Cinemática direta**: DH **padrão** (`Rz(θ)·Tz(d)·Tx(a)·Rx(α)`), com α2 = π para a J3 positiva descer
  como no MuJoCo; por isso θ4 = −q4 e `T_ferr = Rx(π)`. Forma fechada: `x = L1 c1 + L2 c12`,
  `y = L1 s1 + L2 s12`, `z = 0,92 − q3`, `R = Rz(q1 + q2 + q4)`.
- **Jacobiana**: 4×4 em `[vx, vy, vz, ωz]` no mundo (as linhas ωx, ωy da 6×4 são sempre zero).
  `det J = −L1·L2·sin q2`. Manipulabilidade de velocidade linear calculada em `J_xy` (2×2), que é
  a parte que varia: `w = L1·L2·|sin q2|`.
- **Singularidades**: q2 = 0 (braço esticado, fronteira externa, some a direção radial); q2 = ±180°
  (fronteira interna, fora do limite da J2); estrutural: o SCARA nunca inclina a ferramenta.

## Controle por velocidade (Parte D)

- Atuadores `<velocity>` do MuJoCo (`simulacao/atuadores_velocidade.xml`): o código escreve q̇ em `d.ctrl`.
- Lei: `q̇ = J†(q) (ẋ_d + K (x_d − x))`, `K = diag(20, 20, 20, 10) s⁻¹`, x = `[x, y, z, φ]` lido do simulador.
- `J†` = pseudo-inversa (`numpy.linalg.pinv`) ou DLS com λ variável: `λ² = λmax² (1 − (σmin/ε)²)` se
  σmin < ε = 0,04. λmax = 0,02 é o menor valor que garante não pedir mais que 13,08 rad/s para um comando
  de até 0,5 m/s (o ganho do DLS nunca passa de 1/(2λ)). Perto da fronteira (|q2| < 3°) o DLS não pede
  velocidade radial para fora.
- **Limites (Epson, manual LS-B Rev.14, Apêndice A)**: J1+J2 7850 mm/s na ponta → adotamos 13,08 rad/s para
  J1 e J2 (7,85 m/s ÷ 0,6 m); J3 1,1 m/s; J4 2000 °/s. Se uma velocidade passaria do limite, o vetor q̇
  inteiro é dividido pelo mesmo fator (mantém a direção da ferramenta); se uma junta chegaria ao limite
  de posição, ela para nele.
- Os gráficos usam o que foi **medido no simulador**: q e q̇ (`qpos`, `qvel`), posição/orientação do site
  da ponta, e v = `mj_jacSite · qvel`.

## Resultados principais

| Parte | Resultado |
|---|---|
| A | 13 poses: erro máx 2·10⁻¹³ mm e 1·10⁻⁶° (critério < 1 mm, < 0,5°) |
| B | 1000 poses: analítica 100 % (erro máx 4·10⁻¹³ mm); numérica 98,1 % (falhas só com \|q2\| < 2,4°) |
| C | J × diferenças finitas: 3,6·10⁻¹⁰; J × `mj_jacSite`: 2·10⁻¹⁶ |
| D1 | reta a 0,30 m/s: erro máx 0,28 mm, \|e_φ\| ≤ 0,15° |
| D2 | pinv: chattering, 723 passos saturados; DLS: pico 40 % de q̇máx, 0 saturações |
| D3 | esteira a 0,12 m/s: garra a 0,2 mm do centro da peça (5,8 mm sem feedforward) |

## Uso de IA

Resumo; o diário completo, com os episódios e as evidências, está em [`IA.md`](IA.md).
Claude Code (Claude Opus), que teve papel importante: ajudou a estruturar o código em módulos, corrigir bugs,
completar o que faltava a partir da AB1, padronizar os gráficos, formatar o vídeo.
Claude (web) e ChatGPT na pesquisa (folha de dados da Epson, DLS, singularidade); ChatGPT também para conferir e
ajudar nos cálculos da jacobiana que tentei fazer à mão. Não usei servidor MCP: o MuJoCo foi controlado pela API Python.
