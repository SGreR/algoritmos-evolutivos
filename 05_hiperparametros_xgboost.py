import json
import random

import numpy as np
from xgboost import XGBRegressor

from dados_vendas import dividir_treino_validacao_teste, gerar_vendas, mape, montar_features

TAMANHO_POPULACAO = 20
MAX_GERACOES = 60
MAPE_ALVO = 7.0
PACIENCIA = 10
TAXA_MUTACAO = 0.25
ELITISMO = 2
TORNEIO = 3

ESPACO = {
    "n_estimators": (20, 600, "int"),
    "max_depth": (1, 10, "int"),
    "learning_rate": (0.005, 0.4, "log"),
    "subsample": (0.4, 1.0, "float"),
    "colsample_bytree": (0.3, 1.0, "float"),
    "min_child_weight": (1, 20, "int"),
}

X, y, datas = montar_features(gerar_vendas())
treino, validacao, teste = dividir_treino_validacao_teste(len(y))
X_treino, y_treino = X.iloc[treino], y.iloc[treino]
X_val, y_val = X.iloc[validacao], y.iloc[validacao]


def decodificar(cromossomo):
    """Genes vivem em [0, 1]; aqui viram hiperparâmetros reais."""
    params = {}
    for gene, (nome, (minimo, maximo, tipo)) in zip(cromossomo, ESPACO.items()):
        if tipo == "log":
            params[nome] = float(np.exp(np.log(minimo) + gene * (np.log(maximo) - np.log(minimo))))
        else:
            valor = minimo + gene * (maximo - minimo)
            params[nome] = int(round(valor)) if tipo == "int" else float(valor)
    return params


def treinar_e_prever(cromossomo):
    modelo = XGBRegressor(**decodificar(cromossomo), n_jobs=-1, verbosity=0)
    modelo.fit(X_treino, y_treino)
    return modelo.predict(X_val)


def avaliar(populacao):
    previsoes = [treinar_e_prever(c) for c in populacao]
    return previsoes, [mape(y_val, p) for p in previsoes]


def selecao_por_torneio(populacao, erros):
    idx = random.sample(range(len(populacao)), TORNEIO)
    return populacao[min(idx, key=lambda i: erros[i])]


def crossover(pai, mae):
    return [random.choice(par) for par in zip(pai, mae)]


def mutacao(cromossomo):
    return [float(np.clip(g + random.gauss(0, 0.15), 0, 1)) if random.random() < TAXA_MUTACAO else g for g in cromossomo]


def evoluir():
    populacao = [[random.random() for _ in ESPACO] for _ in range(TAMANHO_POPULACAO)]
    historico = []
    melhor_ate_agora, sem_melhora = float("inf"), 0
    for geracao in range(MAX_GERACOES):
        previsoes, erros = avaliar(populacao)
        ordem = np.argsort(erros)
        melhor = int(ordem[0])
        historico.append({
            "geracao": geracao,
            "erros": erros,
            "melhor_erro": erros[melhor],
            "media_erro": float(np.mean(erros)),
            "melhores_params": decodificar(populacao[melhor]),
            "melhor_previsao": previsoes[melhor].tolist(),
        })
        print(f"Geração {geracao:2d} | melhor MAPE: {erros[melhor]:5.2f}% | média: {np.mean(erros):6.2f}% | {decodificar(populacao[melhor])}")

        if erros[melhor] < melhor_ate_agora - 1e-6:
            melhor_ate_agora, sem_melhora = erros[melhor], 0
        else:
            sem_melhora += 1
        if erros[melhor] <= MAPE_ALVO:
            return historico, f"atingiu a meta (MAPE ≤ {MAPE_ALVO:.1f}%)"
        if sem_melhora >= PACIENCIA:
            return historico, f"{PACIENCIA} gerações sem melhora"

        elite = [populacao[i] for i in ordem[:ELITISMO]]
        filhos = [mutacao(crossover(selecao_por_torneio(populacao, erros), selecao_por_torneio(populacao, erros))) for _ in range(TAMANHO_POPULACAO - ELITISMO)]
        populacao = elite + filhos
    return historico, f"limite de {MAX_GERACOES} gerações"


if __name__ == "__main__":
    historico, motivo_parada = evoluir()
    print(f"\nCritério de parada: {motivo_parada}")
    saida = {
        "datas_validacao": [d.strftime("%Y-%m-%d") for d in datas.iloc[validacao]],
        "real_validacao": y_val.tolist(),
        "ingenuo_validacao": X_val["lag_7"].tolist(),
        "geracoes": historico,
        "motivo_parada": motivo_parada,
        "mape_alvo": MAPE_ALVO,
    }
    with open("historico_xgboost.json", "w", encoding="utf-8") as arquivo:
        json.dump(saida, arquivo, ensure_ascii=False)
    print("\nHistórico salvo em historico_xgboost.json")
