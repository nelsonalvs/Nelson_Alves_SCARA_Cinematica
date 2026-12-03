"""
Parte B — Teste de ida e volta da cinemática inversa.

Sorteia N configurações válidas q_i (dentro dos limites), calcula T_i = fkine(q_i)
e verifica se fkine(ikine(T_i)) ≈ T_i. Faz isso para a IK analítica e para a
numérica (DLS iterativo, partindo do home). Também testa os casos que DEVEM
falhar (pose inalcançável, ferramenta inclinada, J3 fora do curso) e confere que
o código avisa em vez de devolver lixo.

Uso:  python testes/teste_ida_volta_ik.py [N]
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cinematica import (HOME, IKErro, Q_MAX, Q_MIN, fkine, ikine, ikine_numerica,  # noqa: E402
                        todas_solucoes)
from cinematica.fkine import rotx, transl  # noqa: E402
from cinematica.ikine import erro_pose  # noqa: E402

DADOS = Path(__file__).resolve().parents[1] / "figuras" / "dados"
TOL_POS, TOL_ORI = 1e-6, 1e-4      # 1 µm e 0,0001°


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    rng = np.random.default_rng(2026)
    Q = rng.uniform(Q_MIN, Q_MAX, size=(N, 4))

    res = {"analitica": [], "numerica": []}
    n_sol = []
    iters = []
    linhas = []
    for q in Q:
        T = fkine(q)
        n_sol.append(len(todas_solucoes(T)))
        # analítica: escolhe a solução mais perto do home (não sabe o q sorteado)
        qa = ikine(T)
        ea = erro_pose(fkine(qa), T)
        res["analitica"].append(ea)
        # numérica: DLS partindo do home
        qn, it, ok = ikine_numerica(T)
        en = erro_pose(fkine(qn), T)
        res["numerica"].append(en if ok else (np.inf, np.inf))
        iters.append(it)
        linhas.append((*q, *qa, ea[0], ea[1], *qn, en[0], en[1], it, int(ok), n_sol[-1]))

    print(f"N = {N} configurações sorteadas dentro dos limites\n")
    for nome, lst in res.items():
        arr = np.array(lst)
        ok = (arr[:, 0] < TOL_POS) & (arr[:, 1] < TOL_ORI)
        fin = np.isfinite(arr[:, 0])
        print(f"IK {nome:<10} sucesso {ok.mean() * 100:6.2f} %   erro máx: posição {arr[fin, 0].max() * 1000:.2e} mm,"
              f" orientação {arr[fin, 1].max():.2e}°")
    it = np.array(iters)
    print(f"IK numérica: iterações média {it.mean():.1f}, máx {it.max()}  (λ = 0,02, tol 1e-10)")
    ns = np.bincount(n_sol, minlength=5)
    print("soluções analíticas válidas por pose: " + ", ".join(f"{k}: {ns[k]}" for k in range(1, 5) if ns[k]))

    # ---------- casos que devem ser recusados ----------
    print("\nCasos inválidos (o código tem que avisar):")
    casos = [
        ("fora do alcance (r = 806 mm, peça vermelha)", transl(0.70, -0.40, 0.85)),
        ("ferramenta inclinada 30°", transl(0.40, 0.0, 0.85) @ rotx(math.radians(30))),
        ("abaixo do curso da J3 (z = 0,60 m)", transl(0.40, 0.0, 0.60)),
        ("perto da base (r = 100 mm, só com |J2| > 150°)", transl(0.10, 0.0, 0.85)),
    ]
    recusados = 0
    for nome, T in casos:
        try:
            q = ikine(T)
            print(f"  ERRO: {nome} devolveu {np.round(q, 3)}")
        except IKErro as e:
            recusados += 1
            print(f"  ok  {nome}: IKErro -> {e}")

    DADOS.mkdir(parents=True, exist_ok=True)
    cab = ("q1,q2,q3,q4,qa1,qa2,qa3,qa4,erro_pos_analitica_m,erro_ori_analitica_deg,"
           "qn1,qn2,qn3,qn4,erro_pos_numerica_m,erro_ori_numerica_deg,iteracoes,convergiu,n_solucoes\n")
    with open(DADOS / "parteB_ida_volta.csv", "w", encoding="utf-8") as f:
        f.write(cab)
        for ln in linhas:
            f.write(",".join(f"{v:.6g}" for v in ln) + "\n")

    arr = np.array(res["analitica"])
    assert np.all(arr[:, 0] < TOL_POS) and np.all(arr[:, 1] < TOL_ORI)
    assert recusados == len(casos)
    _ = HOME


if __name__ == "__main__":
    main()
