# Algoritmos Evolutivos: do "Hello, World!" à previsão de demanda

Código do seminário sobre algoritmos evolutivos apresentado no Clube de Programação e Machine Learning (Infnet).

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SGreR/algoritmos-evolutivos/blob/main/seminario_ag.ipynb)

Os exemplos vão do básico ao aplicado: o mesmo laço de população, fitness, seleção, crossover e mutação, trocando só o que é o gene e o que é o fitness.

## Arquivos

| Arquivo | O que mostra |
|---|---|
| `01_crossover.py` | Crossover sozinho é sorte, não evolução: junta `"paralel_______"` e `"_______epípedo"` em 10.000 experimentos |
| `02_hello_world_ag.py` | Algoritmo genético completo (torneio, crossover, mutação, elitismo) evoluindo até `"Hello, World!"` |
| `03_politica_estoque.py` | Genes numéricos: o AG escolhe ponto de pedido e tamanho do lote de um produto, com o custo de 1 ano simulado como fitness |
| `04_previsao_demanda_ag.py` | O AG escolhe as features e o `alpha` de um Ridge para prever a demanda 7 dias à frente |
| `05_hiperparametros_xgboost.py` | O AG ajusta 6 hiperparâmetros do XGBoost, parando por meta ou por paciência |
| `06_selecao_de_modelos_ag.py` | O AG escolhe modelo (Ridge, Random Forest, XGBoost, k-NN), hiperparâmetros e features para 3 produtos com padrões diferentes |
| `dados_vendas.py` | Vendas diárias sintéticas, montagem das features e MAPE (usado pelos scripts 04 a 06) |
| `seminario_ag.ipynb` | Os exemplos 01 a 04 em um notebook só, pronto para o Colab |

## Como rodar

```bash
pip install -r requirements.txt
python 02_hello_world_ag.py
```

Os scripts 01 a 04 rodam em segundos. O 05 e o 06 levam alguns minutos (o 06, cerca de 5) e salvam o histórico da busca em JSON.

## Observações

- Não há semente fixa: dados de vendas (sintéticos) e buscas mudam a cada execução, então os números variam um pouco. Os custos de estoque são ilustrativos.
- Os erros são medidos em um período de teste que o AG nunca viu durante a busca.
