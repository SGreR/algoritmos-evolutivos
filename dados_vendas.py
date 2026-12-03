import numpy as np
import pandas as pd

HORIZONTE = 7


PERFIS = {
    "crescimento_sazonal": "Crescimento sazonal",
    "promocao_interacao": "Promoção só funciona no fim de semana",
    "maduro_ruidoso": "Produto maduro e ruidoso",
}


def gerar_vendas(dias=730, perfil="crescimento_sazonal"):
    rng = np.random.default_rng()
    datas = pd.date_range("2024-01-01", periods=dias, freq="D")
    t = np.arange(dias)
    fator_semana = np.array([0.90, 0.85, 0.90, 0.95, 1.10, 1.30, 1.00])[datas.dayofweek]
    fator_ano = 1 + 0.15 * np.sin(2 * np.pi * (datas.dayofyear - 80) / 365.25)

    match perfil:
        case "crescimento_sazonal":
            promocao = (rng.random(dias) < 0.08).astype(int)
            demanda = (200 + 0.08 * t) * fator_semana * fator_ano * (1 + 0.35 * promocao) * rng.normal(1, 0.06, dias)
        case "promocao_interacao":
            promocao = (rng.random(dias) < 0.20).astype(int)
            efeito = np.where(datas.dayofweek >= 4, 1.9, 1.0)
            demanda = 300 * np.where(promocao == 1, efeito, 1.0) * rng.normal(1, 0.05, dias)
        case "maduro_ruidoso":
            promocao = (rng.random(dias) < 0.05).astype(int)
            demanda = 150 * (1 + 0.05 * (fator_semana - 1)) * (1 + 0.10 * promocao) * rng.normal(1, 0.20, dias).clip(0.4)
        case _:
            raise ValueError(f"Perfil desconhecido: {perfil}")

    return pd.DataFrame({"data": datas, "demanda": demanda.round(), "promocao": promocao})


def montar_features(df, horizonte=HORIZONTE):
    """Previsão com `horizonte` dias de antecedência: só usa vendas até t - horizonte."""
    d = df.copy()
    feats = pd.DataFrame(index=d.index)
    for lag in [7, 14, 21, 28, 35, 364]:
        if lag >= horizonte:
            feats[f"lag_{lag}"] = d["demanda"].shift(lag)
    base = d["demanda"].shift(horizonte)
    feats["media_7"] = base.rolling(7).mean()
    feats["media_28"] = base.rolling(28).mean()
    feats["desvio_28"] = base.rolling(28).std()
    for dia in range(7):
        feats[f"dia_sem_{dia}"] = (d["data"].dt.dayofweek == dia).astype(int)
    feats["mes_sin"] = np.sin(2 * np.pi * d["data"].dt.month / 12)
    feats["mes_cos"] = np.cos(2 * np.pi * d["data"].dt.month / 12)
    feats["promocao"] = d["promocao"]
    feats["tendencia"] = np.arange(len(d))

    validos = feats.notna().all(axis=1)
    return feats[validos].reset_index(drop=True), d.loc[validos, "demanda"].reset_index(drop=True), d.loc[validos, "data"].reset_index(drop=True)


GRUPOS_DE_FEATURES = {
    "lag_7": ["lag_7"],
    "lag_14": ["lag_14"],
    "lag_21": ["lag_21"],
    "lag_28": ["lag_28"],
    "lag_35": ["lag_35"],
    "lag_364": ["lag_364"],
    "media_7": ["media_7"],
    "media_28": ["media_28"],
    "desvio_28": ["desvio_28"],
    "dia_da_semana": [f"dia_sem_{d}" for d in range(7)],
    "mes": ["mes_sin", "mes_cos"],
    "promocao": ["promocao"],
    "tendencia": ["tendencia"],
}


def dividir_treino_validacao_teste(n, frac_treino=0.70, frac_validacao=0.15):
    fim_treino = int(n * frac_treino)
    fim_validacao = int(n * (frac_treino + frac_validacao))
    return slice(0, fim_treino), slice(fim_treino, fim_validacao), slice(fim_validacao, n)


def mape(real, previsto):
    real, previsto = np.asarray(real, dtype=float), np.asarray(previsto, dtype=float)
    return float(np.mean(np.abs(real - previsto) / real) * 100)
