# Diário de IA — Projeto 2

Ferramentas usadas:

| Ferramenta / modelo | Para quê |
|---|---|
| **Claude Code** (Claude Opus, Anthropic) | estruturar o código em módulos, corrigir bugs e completar o que faltava a partir da AB1, padronizar os gráficos, formatar o vídeo |
| **Claude** (web, Anthropic) | pesquisa: folha de dados da Epson e conceitos (DLS, manipulabilidade, singularidade) |
| **ChatGPT** (OpenAI) | ajudar nos cálculos que tentei fazer à mão (cinemática direta, jacobiana, determinante) e pesquisa |

Não usei servidor MCP: o MuJoCo foi controlado pela API Python.

A IA teve um papel importante neste projeto. O Claude ajudou bastante a estruturar o código (separar cinemática, cenários, testes e gráficos em módulos), a corrigir bugs, a completar o que faltava e a entender o problema. A cena e o robô vêm da AB1, e as decisões de projeto (cenários, o que mostrar, o que aceitar) foram minhas.

Regra adotada: nada entra sem um teste automático ou um gráfico com dado medido no simulador.
Todos os episódios de intervenção abaixo só apareceram assim.

---

## Episódios de uso (sem intervenção)

### U1 — Formatar o vídeo
- **Ferramenta:** Claude Code.
- **Objetivo:** deixar o vídeo no mesmo formato da AB1 (slides intercalados com a simulação, legenda da etapa e painel das juntas sobre a simulação).
- **O que foi meu:** o que entra em cada bloco do vídeo, as referências de estética e a narração, que eu gravei.
- **Pedido (resumo):** formatar os slides nesse padrão, organizar o vídeo em blocos (os da rubrica, V1–V3) e ajudar a editar, com ajustes para caber em 5 min.
- **Resultado:** o Claude ajudou a editar os slides e a montar o vídeo; depois que eu gravei e enviei a narração, ajudou a editar os blocos para o vídeo não passar de 5 min.

### U2 — Adaptar o código da AB1 para o Projeto 2
- **Ferramenta:** Claude Code.
- **Objetivo:** reaproveitar a cena, o robô e a estrutura de simulação da AB1 e completar o que faltava para o Projeto 2.
- **O que mudou:** os atuadores saíram do `scara_ls6.xml` para dois arquivos (`atuadores_posicao.xml` e `atuadores_velocidade.xml`), com duas cenas de topo; os limites de velocidade da folha de dados da Epson entraram como `ctrlrange` dos atuadores de velocidade; a classe `Simulacao` da AB1 virou o `Simulador` de `cenarios/comum.py`, que agora lê as medidas "de sensor" (q, q̇, pose do site, `mj_jacSite`).

### U3 — Pesquisa e entendimento do problema
- **Ferramenta:** ChatGPT e Claude (web).
- **Objetivo:** achar os limites reais de velocidade do LS6-B602S e entender o que fazer com eles; entender por que o DLS resolve a singularidade e como escolher λ.
- **Resultado:** os limites saíram do manual oficial da Epson (série LS-B, Rev.14, Apêndice A: J1+J2 = 7850 mm/s na ponta, J3 = 1100 mm/s, J4 = 2000 °/s). Como o manual só dá a velocidade combinada de J1+J2, a conversão para 13,08 rad/s por junta é uma hipótese declarada no README.

### U4 — Cálculos à mão com ajuda do GPT
- **Ferramenta:** ChatGPT.
- **Objetivo:** tentei fazer alguns cálculos da cinemática à mão (cinemática direta, jacobiana 4×4 e determinante) e o GPT me ajudou.
- **Pedido (resumo):** mandar o que eu tinha feito e pedir ajuda nos passos em que travei. As contas, com as fotos e o pedido, estão em `ia_evidencias/contas_a_mao.pdf`.
- **Resultado:** com a ajuda dele cheguei em `det J = −L1·L2·sin q2` e `w = L1·L2·|sin q2|`. No fim, o código conferiu as contas: `testes/teste_jacobiana.py` compara a jacobiana com diferenças finitas (erro 3,6·10⁻¹⁰) e com a jacobiana do próprio MuJoCo, `mj_jacSite` (2·10⁻¹⁶).

---

## Episódios de intervenção

### I1 — IK numérica com 81 % de acerto
- **Ferramenta:** Claude Code.
- **Objetivo:** IK numérica por DLS iterativo, para comparar com a analítica.
- **Pedido (resumo):** ajuda para implementar a `ikine_numerica` (DLS iterativo pela jacobiana) e o teste de ida e volta com N ≥ 100.
- **O que saiu errado:** a versão feita com a ajuda da IA funcionava nos exemplos soltos, mas o teste de ida e volta com 1000 poses deu **81,4 %** de sucesso.
- **Como foi percebido:** pelo teste automático. Analisando as 186 falhas: 167 terminavam com uma junta presa no limite (163 na J1). Partindo do repouso (J1 = −45°), o passo do DLS vai pelo caminho mais curto no espaço da tarefa, a J1 encosta em ±132° e o corte no limite (`np.clip`) prende o método ali.
- **Correção:** reiniciar o DLS a partir de 6 sementes (J1 em −90°, 0° e 90° × os dois cotovelos) quando não converge.
- **Resultado:** **98,1 %**. As 19 falhas restantes têm todas |q2| < 2,4°, perto da singularidade do braço esticado, onde o DLS com λ fixo converge devagar. Isso é coerente com a Parte C.
- **Evidência:** `ia_evidencias/I1_ik_numerica_antes_depois.png` (sucesso antes × depois e J1 presa no limite nas falhas); diff em `cinematica/ikine.py` (função `_dls` e lista `_SEMENTES`).

### I2 — Erro fixo de 1 mm em z e a hipótese errada
- **Ferramenta:** Claude Code.
- **Objetivo:** cenário 1, reta com perfil trapezoidal a altura constante.
- **O que saiu errado:** durante a reta sobrava um erro constante de ~1 mm em z (z medido 0,919 m, desejado 0,920 m).
- **Primeira explicação da IA (errada):** faltaria compensação de gravidade no corpo `punho` (só o `fuso` tinha `gravcomp`), e o servo de velocidade, só proporcional, deixaria o peso virar erro. Ela adicionou `gravcomp` no punho e aumentou o kv da J4 (20 → 60).
- **Como foi percebido que estava errada:** rodando de novo. O erro de orientação caiu (0,54° → 0,15°), mas **z continuou 0,919 m**, ou seja, a gravidade não era a causa.
- **Causa real:** a trajetória foi planejada em z = 0,92 m, que corresponde a **J3 = 0, exatamente o limite da junta**. A função `limitar()` segura a junta 1 mm antes do batente (`margem = 1e-3`), daí o 0,919.
- **Correção:** trabalhar a 10 mm do batente (`Z_ALTO = 0,91`). Erro máx na reta: 1,04 mm → **0,28 mm**.
- **Lição:** não planejar trajetória em cima de limite de junta.
- **Evidência:** `ia_evidencias/I2_erro_z_antes_depois.png` (erro em z ao longo da reta, antes × depois).

### I3 — DLS preso na singularidade (e a primeira correção que piorou outra coisa)
- **Ferramenta:** Claude Code.
- **Objetivo:** cenário 2, comparar pseudo-inversa pura × DLS numa reta que atravessa r = 600 mm.
- **Pedido (resumo):** ajuda para implementar o DLS com λ em função de σmin.
- **O que saiu errado (1):** com o λmax = 0,05 sugerido pela IA (sem justificativa), o gráfico de comparação mostrou que, na ida, o DLS passava suave, mas levava o braço até q2 = 0,0° exato (o alvo estava fora do alcance). Na volta, com σmin = 0, o ganho do DLS na direção radial, σ/(σ² + λ²), é zero: o braço ficou parado ~0,45 s, o erro subiu a 90 mm e depois ele escapou com um tranco a 100 % de q̇máx.
- **Primeira correção sugerida pela IA (2):** um limite virtual |q2| ≥ 2°, sobrescrevendo q̇2 no espaço das juntas, e λmax pela conta (ver abaixo). O pico caiu para 56 %, mas o slide "depois" mostrou erro de 85 mm na espera, **maior** que o da pseudo-inversa. No CSV: a ponta girou 7° na tangente e φ errou 31°. Sobrescrever só q̇2 descoordena as outras juntas.
- **Correção final:** no espaço da **tarefa**: com |q2| < 3°, retirar só a componente radial para fora do comando (não pedir velocidade numa direção que o braço não tem). λmax tirado da conta: o ganho máximo do DLS é 1/(2λ); para um comando de até 0,5 m/s não pedir mais que 13,08 rad/s, λ ≥ 0,5/(2·13,08) = 0,019 → λmax = 0,02.
- **Resultado:** DLS com pico de **40 %** de q̇máx, 0 passos saturados, erro com alvo alcançável de 1,9 mm, direção e φ mantidos. A pseudo-inversa, no mesmo trajeto, fica em chattering (J2 a ±70 % de q̇máx por 1,45 s, 723 passos saturados).
- **Evidência:** `ia_evidencias/cenario2_comparacao_ANTES.png`, `ia_evidencias/cenario2_comparacao_PROTECAO_JUNTA.png` × `figuras/cenario2_comparacao.png`.

### I4 — Esteira andando duas vezes mais rápido
- **Ferramenta:** Claude Code.
- **Objetivo:** cenário 3, esteira cinemática movendo a peça a 0,12 m/s.
- **O que saiu errado:** a esteira montada com ajuda da IA somava v·dt na posição da peça **e** punha a velocidade da junta livre igual a v. O `mj_step` integrava essa velocidade de novo e a peça andava a 0,24 m/s.
- **Como foi percebido:** o script mede a distância entre a garra e o centro da peça no instante da pega: deu **355 mm**, em vez de perto de zero.
- **Correção:** empurrar só a posição (velocidade em x = 0). Distância na pega: **0,2 mm** (com feedforward).
- **Evidência:** comentário e diff em `cenarios/comum.py` (método `_esteira`); saída do `cenario3_esteira.py`.

---

## O que a IA sozinha não fez

- Não percebeu que a trajetória tinha sido planejada em cima do limite da J3; a primeira explicação dela (gravidade) estava errada (I2).
- Não justificou o λ do DLS; o primeiro valor foi escolhido sem conta (I3).
- A primeira correção do DLS resolveu um número (pico de q̇) e piorou outro (erro e orientação). Só o gráfico com tudo junto mostrou isso (I3).
- Nos quatro casos, o código "rodava". Os erros só apareceram com teste automático ou gráfico de dado medido.
- A escolha do cenário 3 (pegar com a esteira andando, ligado à aplicação da AB1) e do que cabe em 5 minutos de vídeo é decisão de projeto, não da ferramenta.

## Da AB1 (para registro)

Na AB1 já tinham aparecido: um ganho da J3 sugerido pela IA que fazia a simulação explodir (`Nan, Inf or huge value in QACC at DOF 2`) e uma previsão errada do formato do espaço de trabalho, corrigida pela figura calculada com `mj_kinematics`.
