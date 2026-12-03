import random

ALVO = "paralelepípedo"
PAI = "paralel_______"
MAE = "_______epípedo"
EXPERIMENTOS = 10_000


def crossover(pai, mae):
    ponto = random.randint(1, len(pai) - 1)
    return pai[:ponto] + mae[ponto:]


def geracoes_ate_acertar(pai, mae, alvo):
    geracao = 0
    filho = ""
    while filho != alvo:
        geracao += 1
        filho = crossover(pai, mae)
    return geracao


if __name__ == "__main__":
    print("Uma tentativa, passo a passo:")
    for geracao in range(1, 11):
        filho = crossover(PAI, MAE)
        print(f"  Geração {geracao:2d}: {filho}")
        if filho == ALVO:
            print("  Alvo encontrado!")
            break

    resultados = [geracoes_ate_acertar(PAI, MAE, ALVO) for _ in range(EXPERIMENTOS)]
    print(f"\n{EXPERIMENTOS} experimentos:")
    print(f"  Menor nº de gerações: {min(resultados)}")
    print(f"  Maior nº de gerações: {max(resultados)}")
    print(f"  Média:                {sum(resultados) / len(resultados):.1f}")
    print(f"  Esperado (1 ponto de corte certo em {len(PAI) - 1}): {len(PAI) - 1}")
    print("\nConclusão: só funciona porque a resposta já está dividida entre pai e mãe.")
    print("Sem fitness, seleção e mutação é sorte, não evolução.")
