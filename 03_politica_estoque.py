import matplotlib.pyplot as plt
import numpy as np

DIAS = 365
DEMANDA_MEDIA, DEMANDA_DESVIO = 20, 8
PRAZO_ENTREGA = 5
CUSTO_ESTOCAGEM = 0.10
CUSTO_FALTA = 5.00
CUSTO_PEDIDO = 100.00

LIMITES = np.array([[0, 250], [20, 500]])
TAMANHO_POPULACAO = 30
GERACOES = 30
TAXA_MUTACAO = 0.3
ELITISMO = 2
GERACOES_PARA_MOSTRAR = [0, 3, 10, 29]

DEMANDA = np.random.default_rng().normal(DEMANDA_MEDIA, DEMANDA_DESVIO, DIAS).clip(0).round()


def simular(ponto_pedido, lote):
    """Um ano de operação; devolve (estocagem, falta, pedidos) em reais."""
    ponto_pedido, lote = round(ponto_pedido), round(lote)
    estoque = ponto_pedido + lote
    chegadas = np.zeros(DIAS + PRAZO_ENTREGA + 1)
    estocagem = falta = pedidos = 0.0
    for dia in range(DIAS):
        estoque += chegadas[dia]
        vendido = min(estoque, DEMANDA[dia])
        falta += (DEMANDA[dia] - vendido) * CUSTO_FALTA
        estoque -= vendido
        estocagem += estoque * CUSTO_ESTOCAGEM
        a_caminho = chegadas[dia + 1 : dia + PRAZO_ENTREGA + 1].sum()
        if estoque + a_caminho <= ponto_pedido:
            chegadas[dia + PRAZO_ENTREGA] += lote
            pedidos += CUSTO_PEDIDO
    return estocagem, falta, pedidos


def custo_total(individuo):
    return sum(simular(*individuo))


def selecao_por_torneio(populacao, custos, rng, k=3):
    idx = rng.choice(len(populacao), k, replace=False)
    return populacao[idx[np.argmin(custos[idx])]]


def crossover(pai, mae, rng):
    peso = rng.random(2)
    return peso * pai + (1 - peso) * mae


def mutacao(individuo, rng):
    amplitude = LIMITES[:, 1] - LIMITES[:, 0]
    sorteio = rng.random(2) < TAXA_MUTACAO
    individuo = individuo + sorteio * rng.normal(0, 0.08 * amplitude)
    return individuo.clip(LIMITES[:, 0], LIMITES[:, 1])


def evoluir(rng):
    populacao = rng.uniform(LIMITES[:, 0], LIMITES[:, 1], (TAMANHO_POPULACAO, 2))
    retratos = {}
    for geracao in range(GERACOES):
        custos = np.array([custo_total(ind) for ind in populacao])
        if geracao in GERACOES_PARA_MOSTRAR:
            retratos[geracao] = populacao.copy()
        melhor = populacao[np.argmin(custos)]
        if geracao % 5 == 0 or geracao == GERACOES - 1:
            print(f"Geração {geracao:2d} | ponto de pedido {melhor[0]:5.0f} | lote {melhor[1]:5.0f} | custo R$ {reais(custos.min()):>6}")

        elite = populacao[np.argsort(custos)[:ELITISMO]]
        filhos = [
            mutacao(crossover(selecao_por_torneio(populacao, custos, rng), selecao_por_torneio(populacao, custos, rng), rng), rng)
            for _ in range(TAMANHO_POPULACAO - ELITISMO)
        ]
        populacao = np.vstack([elite, filhos])
    return retratos, melhor


def mapa_de_custos(resolucao=50):
    pontos = np.linspace(*LIMITES[0], resolucao)
    lotes = np.linspace(*LIMITES[1], resolucao)
    custos = np.array([[custo_total((p, q)) for p in pontos] for q in lotes])
    return pontos, lotes, custos


def reais(valor):
    return f"{valor:,.0f}".replace(",", ".")


def imprimir_politica(nome, individuo):
    estocagem, falta, pedidos = simular(*individuo)
    print(f"{nome:<22} ponto {individuo[0]:4.0f} · lote {individuo[1]:4.0f} → "
          f"estocagem R$ {reais(estocagem)} + falta R$ {reais(falta)} + pedidos R$ {reais(pedidos)} = R$ {reais(estocagem + falta + pedidos)}")


if __name__ == "__main__":
    rng = np.random.default_rng()
    retratos, melhor = evoluir(rng)

    print()
    imprimir_politica("Regra de bolso", (DEMANDA_MEDIA * PRAZO_ENTREGA, DEMANDA_MEDIA * 7))
    imprimir_politica("Escolhida pelo AG", melhor)

    pontos, lotes, custos = mapa_de_custos()
    fig, eixos = plt.subplots(1, len(retratos), figsize=(19, 4.0), sharey=True)
    for eixo, (geracao, pop) in zip(eixos, retratos.items()):
        mapa = eixo.pcolormesh(pontos, lotes, custos / 1000, cmap="YlOrRd", vmax=np.percentile(custos, 85) / 1000, shading="auto")
        eixo.scatter(pop[:, 0], pop[:, 1], color="#15302a", edgecolor="white", s=40, zorder=3)
        eixo.set_title(f"Geração {geracao}")
        eixo.set_xlabel("ponto de pedido (unidades)")
    eixos[0].set_ylabel("tamanho do lote (unidades)")
    fig.colorbar(mapa, ax=eixos, label="custo anual (mil R$)", pad=0.01)
    fig.savefig("03_politica_estoque.png", dpi=150, bbox_inches="tight")
    print("\nGráfico salvo em 03_politica_estoque.png")
