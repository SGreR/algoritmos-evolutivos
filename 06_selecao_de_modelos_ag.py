import json
import random

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from dados_vendas import GRUPOS_DE_FEATURES, PERFIS, dividir_treino_validacao_teste, gerar_vendas, mape, montar_features

TAMANHO_POPULACAO = 24
MAX_GERACOES = 40
PACIENCIA = 10
TAXA_MUTACAO = 0.2
TAXA_TROCA_DE_MODELO = 0.08
ELITISMO = 2
TORNEIO = 2

ESPACOS = {
    "Ridge": {"alpha": (1e-3, 1e3, "log")},
    "Random Forest": {
        "n_estimators": (20, 300, "int"),
        "max_depth": (2, 20, "int"),
        "min_samples_leaf": (1, 20, "int"),
        "max_features": (0.2, 1.0, "float"),
    },
    "XGBoost": {
        "n_estimators": (20, 600, "int"),
        "max_depth": (1, 10, "int"),
        "learning_rate": (0.005, 0.4, "log"),
        "subsample": (0.4, 1.0, "float"),
        "colsample_bytree": (0.3, 1.0, "float"),
        "min_child_weight": (1, 20, "int"),
    },
    "k-NN": {"n_neighbors": (1, 40, "int"), "weights": (0, 1, "escolha:uniform,distance")},
}
MODELOS = list(ESPACOS)
GRUPOS = list(GRUPOS_DE_FEATURES)
TAXA_MUTACAO_BIT = 0.08


def preparar_serie(perfil):
    X, y, datas = montar_features(gerar_vendas(perfil=perfil))
    treino, validacao, teste = dividir_treino_validacao_teste(len(y))
    return {
        "X_treino": X.iloc[treino], "y_treino": y.iloc[treino],
        "X_val": X.iloc[validacao], "y_val": y.iloc[validacao], "datas_val": datas.iloc[validacao],
        "X_treino_val": X.iloc[: validacao.stop], "y_treino_val": y.iloc[: validacao.stop],
        "X_teste": X.iloc[teste], "y_teste": y.iloc[teste], "datas_teste": datas.iloc[teste],
    }


def criar_individuo(modelo=None):
    """Cromossomo = modelo + genes de TODOS os modelos (só os do ativo são expressos) + bits de features."""
    return {
        "modelo": modelo or random.choice(MODELOS),
        "genes": {m: [random.random() for _ in ESPACOS[m]] for m in MODELOS},
        "features": [random.randint(0, 1) for _ in GRUPOS],
    }


def colunas_do(individuo):
    return [col for bit, grupo in zip(individuo["features"], GRUPOS) if bit for col in GRUPOS_DE_FEATURES[grupo]]


def grupos_do(individuo):
    return [grupo for bit, grupo in zip(individuo["features"], GRUPOS) if bit]


def decodificar_gene(gene, minimo, maximo, tipo):
    if tipo == "log":
        return float(np.exp(np.log(minimo) + gene * (np.log(maximo) - np.log(minimo))))
    if tipo.startswith("escolha:"):
        opcoes = tipo.split(":")[1].split(",")
        return opcoes[min(int(gene * len(opcoes)), len(opcoes) - 1)]
    valor = minimo + gene * (maximo - minimo)
    return int(round(valor)) if tipo == "int" else float(valor)


def hiperparametros(individuo):
    modelo = individuo["modelo"]
    return {nome: decodificar_gene(g, *faixa) for g, (nome, faixa) in zip(individuo["genes"][modelo], ESPACOS[modelo].items())}


def construir_modelo(individuo):
    params = hiperparametros(individuo)
    match individuo["modelo"]:
        case "Ridge":
            return make_pipeline(StandardScaler(), Ridge(**params))
        case "Random Forest":
            return RandomForestRegressor(**params, n_jobs=-1)
        case "XGBoost":
            return XGBRegressor(**params, n_jobs=-1, verbosity=0)
        case "k-NN":
            return make_pipeline(StandardScaler(), KNeighborsRegressor(**params))


def avaliar(individuo, serie):
    colunas = colunas_do(individuo)
    if not colunas:
        return np.full(len(serie["y_val"]), np.nan), float("inf")
    modelo = construir_modelo(individuo).fit(serie["X_treino"][colunas], serie["y_treino"])
    previsao = modelo.predict(serie["X_val"][colunas])
    return previsao, mape(serie["y_val"], previsao)


def avaliar_no_teste(individuo, serie):
    colunas = colunas_do(individuo)
    modelo = construir_modelo(individuo).fit(serie["X_treino_val"][colunas], serie["y_treino_val"])
    previsao = modelo.predict(serie["X_teste"][colunas])
    return previsao, mape(serie["y_teste"], previsao)


def selecao_por_torneio(populacao, erros):
    idx = random.sample(range(len(populacao)), TORNEIO)
    return populacao[min(idx, key=lambda i: erros[i])]


def crossover(pai, mae):
    return {
        "modelo": random.choice([pai["modelo"], mae["modelo"]]),
        "genes": {m: [random.choice(par) for par in zip(pai["genes"][m], mae["genes"][m])] for m in MODELOS},
        "features": [random.choice(par) for par in zip(pai["features"], mae["features"])],
    }


def mutacao(individuo):
    genes = {
        m: [float(np.clip(g + random.gauss(0, 0.15), 0, 1)) if random.random() < TAXA_MUTACAO else g for g in lista]
        for m, lista in individuo["genes"].items()
    }
    modelo = random.choice(MODELOS) if random.random() < TAXA_TROCA_DE_MODELO else individuo["modelo"]
    features = [1 - b if random.random() < TAXA_MUTACAO_BIT else b for b in individuo["features"]]
    return {"modelo": modelo, "genes": genes, "features": features}


def evoluir(serie):
    populacao = [criar_individuo(MODELOS[i % len(MODELOS)]) for i in range(TAMANHO_POPULACAO)]
    historico = []
    melhor_ate_agora, sem_melhora = float("inf"), 0
    for geracao in range(MAX_GERACOES):
        previsoes, erros = zip(*(avaliar(ind, serie) for ind in populacao))
        melhor = int(np.argmin(erros))
        campeao = populacao[melhor]
        historico.append({
            "geracao": geracao,
            "erros": [min(e, 1e3) for e in erros],
            "modelos": [ind["modelo"] for ind in populacao],
            "melhor_erro": erros[melhor],
            "media_erro": float(np.mean([e for e in erros if np.isfinite(e)])),
            "melhor_modelo": populacao[melhor]["modelo"],
            "melhores_params": hiperparametros(populacao[melhor]),
            "melhores_features": grupos_do(populacao[melhor]),
            "melhor_previsao": previsoes[melhor].tolist(),
        })
        contagem = {m: sum(ind["modelo"] == m for ind in populacao) for m in MODELOS}
        print(f"Geração {geracao:2d} | melhor: {populacao[melhor]['modelo']:13s} {erros[melhor]:5.2f}% | features: {sum(populacao[melhor]['features']):2d} | população: {contagem}")

        if erros[melhor] < melhor_ate_agora - 1e-6:
            melhor_ate_agora, sem_melhora = erros[melhor], 0
        else:
            sem_melhora += 1
        if sem_melhora >= PACIENCIA:
            return historico, f"{PACIENCIA} gerações sem melhora", campeao

        elite = [populacao[i] for i in np.argsort(erros)[:ELITISMO]]
        filhos = [mutacao(crossover(selecao_por_torneio(populacao, erros), selecao_por_torneio(populacao, erros))) for _ in range(TAMANHO_POPULACAO - ELITISMO)]
        populacao = elite + filhos
    return historico, f"limite de {MAX_GERACOES} gerações", campeao


def rodar_serie(perfil):
    serie = preparar_serie(perfil)
    print(f"\n=== {PERFIS[perfil]} ===")
    historico, motivo_parada, campeao = evoluir(serie)
    vencedor = historico[-1]
    previsao_teste, erro_teste = avaliar_no_teste(campeao, serie)
    ingenuo_teste = serie["X_teste"]["lag_7"]
    print(f"Critério de parada: {motivo_parada}")
    print(f"Vencedor: {vencedor['melhor_modelo']} {vencedor['melhores_params']}")
    print(f"Features: {vencedor['melhores_features']}")
    print(f"MAPE na validação (usada na busca): {vencedor['melhor_erro']:5.2f}%")
    print(f"MAPE no teste (nunca visto):        {erro_teste:5.2f}%  | ingênuo: {mape(serie['y_teste'], ingenuo_teste):5.2f}%")
    return {
        "perfil": perfil,
        "titulo": PERFIS[perfil],
        "datas_validacao": [d.strftime("%Y-%m-%d") for d in serie["datas_val"]],
        "real_validacao": serie["y_val"].tolist(),
        "ingenuo_validacao": serie["X_val"]["lag_7"].tolist(),
        "geracoes": historico,
        "motivo_parada": motivo_parada,
        "datas_teste": [d.strftime("%Y-%m-%d") for d in serie["datas_teste"]],
        "real_teste": serie["y_teste"].tolist(),
        "ingenuo_teste": ingenuo_teste.tolist(),
        "previsao_teste": previsao_teste.tolist(),
        "erro_teste": erro_teste,
    }


if __name__ == "__main__":
    saida = {"modelos": MODELOS, "series": [rodar_serie(perfil) for perfil in PERFIS]}
    with open("historico_modelos.json", "w", encoding="utf-8") as arquivo:
        json.dump(saida, arquivo, ensure_ascii=False)
    print("\nHistórico salvo em historico_modelos.json")
