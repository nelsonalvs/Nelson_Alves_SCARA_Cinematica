"""Cinemática do SCARA (base Epson LS6-B602S): direta, inversa, jacobiana e manipulabilidade."""

from .fkine import erro_orientacao_graus, fkine, pose_tarefa, referenciais, tabela_dh
from .ikine import IKErro, ikine, ikine_numerica, todas_solucoes
from .jacobiana import (elipse_velocidade, jacobiana_geometrica, jacobiana_tarefa,
                        jacobiana_tarefa_analitica, jacobiana_xy, metricas)
from .robo import *  # noqa: F401,F403
