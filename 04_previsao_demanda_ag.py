import random

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dados_vendas import (
    GRUPOS_DE_FEATURES,
    HORIZONTE,
    dividir_treino_validacao_teste,
    gerar_vendas,
    mape,
    montar_features,
)

NOMES_GRUPOS = list(GRUPOS_DE_FEATURES)
TAMANHO_POPULACAO = 30
GERACOES = 25
TAXA_MUTACAO_BIT = 0.08
DESVIO_ALPHA = 0.5
ELITISMO = 2
TORNEIO = 3

X, y, datas = montar_features(gerar_vendas())
treino, validacao, teste = dividir_treino_validacao_teste(len(y))
cache_fitness = {}


def criar_individuo():
    """Cromossomo = (bits: usa ou não cada grupo de feature, log10 do alpha do Ridge)."""
    bits = tuple(random.randint(0, 1) for _ in NOMES_GRUPOS)
    return bits, random.uniform(-3, 3)


def colunas_do(individuo):
    bits, _ = individuo
    return [col for bit, grupo in zip(bits, NOMES_GRUPOS) if bit for col in GRUPOS_DE_FEATURES[grupo]]


def treinar(individuo, fim_treino):
    modelo = make_pipeline(StandardScaler(), Ridge(alpha=10 ** individuo[1]))
    colunas = colunas_do(individuo)
    modelo.fit(X.loc[: fim_treino - 1, colunas], y[:fim_treino])
    return modelo, colunas


def fitness(individuo):
    """Erro (MAPE %) na validação: quanto menor, melhor."""
    chave = (individuo[0], round(individuo[1], 3))
    if chave not in cache_fitness:
        if not any(individuo[0]):
            cache_fitness[chave] = float("inf")
        else:
            modelo, colunas = treinar(individuo, treino.stop)
            cache_fitness[chave] = mape(y[validacao], modelo.predict(X.loc[validacao.start : validacao.stop - 1, colunas]))
    return cache_fitness[chave]


def selecao_por_torneio(populacao):
    return min(random.sample(populacao, TORNEIO), key=fitness)


def crossover(pai, mae):
    bits = tuple(random.choice(par) for par in zip(pai[0], mae[0]))
    return bits, random.choice([pai[1], mae[1]])


def mutacao(individuo):
    bits = tuple(1 - b if random.random() < TAXA_MUTACAO_BIT else b for b in individuo[0])
    alpha = float(np.clip(individuo[1] + random.gauss(0, DESVIO_ALPHA), -3, 3))
    return bits, alpha


def evoluir():
    populacao = [criar_individuo() for _ in range(TAMANHO_POPULACAO)]
    historico = []
    for geracao in range(GERACOES):
        populacao.sort(key=fitness)
        melhor = populacao[0]
        historico.append(fitness(melhor))
        print(f"Geração {geracao:2d} | MAPE validação: {fitness(melhor):5.2f}% | features: {sum(melhor[0])}")

        nova_populacao = populacao[:ELITISMO]
        while len(nova_populacao) < TAMANHO_POPULACAO:
            nova_populacao.append(mutacao(crossover(selecao_por_torneio(populacao), selecao_por_torneio(populacao))))
        populacao = nova_populacao
    return min(populacao, key=fitness), historico


if __name__ == "__main__":
    melhor, historico = evoluir()

    grupos_escolhidos = [g for bit, g in zip(melhor[0], NOMES_GRUPOS) if bit]
    print(f"\nFeatures escolhidas pelo AG: {grupos_escolhidos}")
    print(f"Alpha do Ridge: {10 ** melhor[1]:.4f}")

    modelo, colunas = treinar(melhor, validacao.stop)
    real_teste = y[teste].to_numpy()
    previsto = modelo.predict(X.loc[teste.start : teste.stop - 1, colunas])
    ingenuo = X.loc[teste.start : teste.stop - 1, "lag_7"].to_numpy()
    todas = (tuple([1] * len(NOMES_GRUPOS)), 0.0)
    modelo_todas, colunas_todas = treinar(todas, validacao.stop)
    previsto_todas = modelo_todas.predict(X.loc[teste.start : teste.stop - 1, colunas_todas])

    print(f"\nMAPE no teste (dados nunca vistos), previsão {HORIZONTE} dias à frente:")
    print(f"  Ingênuo (mesmo dia da semana passada): {mape(real_teste, ingenuo):5.2f}%")
    print(f"  Ridge com todas as features:           {mape(real_teste, previsto_todas):5.2f}%")
    print(f"  Ridge com features escolhidas pelo AG: {mape(real_teste, previsto):5.2f}%")

    fig, (eixo_prev, eixo_fit) = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    datas_teste = datas[teste]
    eixo_prev.plot(datas_teste, real_teste, color="black", linewidth=1.8, label="Demanda real")
    eixo_prev.plot(datas_teste, ingenuo, color="gray", linestyle="--", linewidth=1.2, label=f"Ingênuo ({mape(real_teste, ingenuo):.1f}%)")
    eixo_prev.plot(datas_teste, previsto, color="crimson", linewidth=2, label=f"Ridge + AG ({mape(real_teste, previsto):.1f}%)")
    eixo_prev.set_title(f"Previsão de demanda {HORIZONTE} dias à frente (período de teste)")
    eixo_prev.legend()
    eixo_prev.grid(alpha=0.3)
    eixo_fit.plot(historico, marker="o", color="crimson")
    eixo_fit.set_title("Melhor MAPE por geração (validação)")
    eixo_fit.set_xlabel("Geração")
    eixo_fit.set_ylabel("MAPE %")
    eixo_fit.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("04_resultado.png", dpi=150)
    print("\nGráfico salvo em 04_resultado.png")
