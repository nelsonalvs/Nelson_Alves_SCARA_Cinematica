# Evidências do diário de IA

Cada arquivo daqui mostra um episódio do [`IA.md`](../IA.md): o erro da IA e o resultado depois da correção.

| Episódio | Arquivo | O que mostra |
|---|---|---|
| **I1** — IK numérica com 81 % | `I1_ik_numerica_antes_depois.png` | sucesso no teste de 1000 poses: 81,4 % → 98,1 %; nas falhas do "antes", a J1 parava no limite de ±132° |
| **I2** — erro de 1 mm em z | `I2_erro_z_antes_depois.png` | erro em z na reta: preso em −1 mm (J3 no batente) → perto de zero |
| **I3** — DLS preso na singularidade | `cenario2_comparacao_ANTES.png` × `figuras/cenario2_comparacao.png` | na volta o braço ficava parado ~0,45 s, com erro até 90 mm e tranco a 100 % da velocidade máxima |
| **I3** — primeira correção | `cenario2_comparacao_PROTECAO_JUNTA.png` | a velocidade caiu, mas o erro na espera subiu para 85 mm e o giro da garra errou 31° |
| **U4** — cálculos à mão com ajuda do GPT | [`contas_a_mao.pdf`](contas_a_mao.pdf) | fotos das contas da jacobiana e do determinante, e o que cada uma calcula |

O I4 (esteira 2× mais rápida) não tem arquivo: a evidência é a distância garra–peça impressa pelo
`cenarios/cenario3_esteira.py` (355 mm antes, 0,2 mm depois).
