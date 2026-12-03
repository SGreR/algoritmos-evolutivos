import random
import string

import matplotlib.pyplot as plt

ALVO = "Hello, World!"
GENES = string.ascii_letters + " ,!"
TAMANHO_POPULACAO = 100
TAXA_MUTACAO = 0.02
ELITISMO = 2
TORNEIO = 3
MAX_GERACOES = 1000


def criar_individuo():
    return "".join(random.choice(GENES) for _ in ALVO)


def fitness(individuo):
    return sum(a == b for a, b in zip(individuo, ALVO)) / len(ALVO)


def selecao_por_torneio(populacao):
    competidores = random.sample(populacao, TORNEIO)
    return max(competidores, key=fitness)


def crossover(pai, mae):
    ponto = random.randint(1, len(pai) - 1)
    return pai[:ponto] + mae[ponto:]


def mutacao(individuo):
    return "".join(random.choice(GENES) if random.random() < TAXA_MUTACAO else gene for gene in individuo)


def evoluir():
    populacao = [criar_individuo() for _ in range(TAMANHO_POPULACAO)]
    historico_melhor, historico_media = [], []

    for geracao in range(MAX_GERACOES):
        populacao.sort(key=fitness, reverse=True)
        melhor = populacao[0]
        historico_melhor.append(fitness(melhor))
        historico_media.append(sum(map(fitness, populacao)) / len(populacao))

        if geracao % 10 == 0 or fitness(melhor) == 1:
            print(f"Geração {geracao:4d} | melhor: {melhor!r} | fitness: {fitness(melhor):.2f}")
        if fitness(melhor) == 1:
            break

        nova_populacao = populacao[:ELITISMO]
        while len(nova_populacao) < TAMANHO_POPULACAO:
            pai, mae = selecao_por_torneio(populacao), selecao_por_torneio(populacao)
            nova_populacao.append(mutacao(crossover(pai, mae)))
        populacao = nova_populacao

    return historico_melhor, historico_media


if __name__ == "__main__":
    melhor, media = evoluir()

    plt.figure(figsize=(9, 4.5))
    plt.plot(melhor, label="Melhor indivíduo", linewidth=2.5)
    plt.plot(media, label="Média da população", linewidth=2, alpha=0.8)
    plt.xlabel("Geração")
    plt.ylabel("Fitness (nota)")
    plt.title(f"AG evoluindo até \"{ALVO}\"")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("02_fitness_hello_world.png", dpi=150)
    print("\nGráfico salvo em 02_fitness_hello_world.png")
